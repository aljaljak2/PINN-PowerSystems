"""Chronos-2 farm-level multivariate forecaster (zero-shot and fine-tuned), M2-compatible outputs.

One forecasting task ("group") = one farm at one cutoff t (the M2 anchor gidx, inclusive):
  targets      : ws, sin_wd, cos_wd, TI, temp for every turbine           -> 5*N series
  known-future : hour_sin, hour_cos (+ NWP ws100/sin100/cos100/t2m if cfg["nwp"])
  past-only    : ERA5 ws100/sin100/cos100/msl/dp_3h if cfg["era5"]
Chronos-2 group attention mixes all turbines/variables of the farm, i.e. the spatial structure is
learned from the cross-series attention instead of hand-made upwind features.

Changes vs pokusaj2.ipynb (see lpw/NOTES.md):
  * vane removed from targets (it is yaw misalignment = a control variable, M1 is fed vane=0 in the
    M2 evaluation and Model 3 chooses it) - forecasting it makes no sense for the control loop.
  * whole-farm groups instead of K=6 neighbour clusters (Penmanshiel 14 turbines * 5 vars = 70 series
    is cheap for group attention; no duplicated turbines across clusters at inference).
  * data built from the full SCADA (all operating states, only sensor_drift/core_nan removed),
    exactly like M2, instead of the M1-clean table (which deletes curtailment/stop periods and
    leaves the context full of holes).
  * prediction_length 36 (6 h) so every M2 horizon (10m..6h) is covered.
"""
import numpy as np, torch

from .farm import HORIZON_STEPS, N_H, MAX_H

VARS = ["ws", "sin", "cos", "ti", "tp"]
PRED_LEN = MAX_H  # 36


def prep_arrays(s):
    """Per-variable (T, N) float32 arrays + covariate (T, k) arrays, cached on the state dict."""
    if "_c2" in s:
        return s["_c2"]
    wr = np.deg2rad(s["wd"])
    A = {"ws": s["ws"], "sin": np.sin(wr).astype(np.float32), "cos": np.cos(wr).astype(np.float32),
         "ti": np.clip(s["ti"], 0, 1.5).astype(np.float32), "tp": s["tp"]}
    tgt = np.stack([A[v] for v in VARS], axis=1)  # (T, 5, N)
    T = tgt.shape[0]
    tgt = tgt.reshape(T, -1)                        # (T, 5N) ordered var-major: idx = v*N + i
    g = s["grid"]
    hf = (g.hour + g.minute / 60.0).to_numpy(np.float32)
    cal = np.stack([np.sin(2 * np.pi * hf / 24), np.cos(2 * np.pi * hf / 24)], 1).astype(np.float32)
    nwp = s["nwp_raw"][:, :4]                      # ws100, sin100, cos100, t2m  (NaN where missing)
    e = s["era5_c_raw"]                            # era5 causal cols: pick ws100, sin100, cos100, msl, dp_3h
    era5 = e[:, [6, 8, 9, 2, 3]].astype(np.float32)
    s["_c2"] = dict(tgt=np.ascontiguousarray(tgt), cal=cal, nwp=nwp.astype(np.float32), era5=era5, N=len(s["turbines"]))
    return s["_c2"]


def build_batch(s, gidxs, cfg, with_target=False):
    """Returns tensors for Chronos2Model.forward for a list of cutoffs (each its own group)."""
    P = prep_arrays(s)
    L, H = cfg["L"], PRED_LEN
    nt = P["tgt"].shape[1]
    ctx, fcov, ftgt, gid = [], [], [], []
    for b, g in enumerate(gidxs):
        lo, hi = g - L + 1, g + 1
        blocks_c = [P["tgt"][lo:hi].T]
        blocks_f = [np.full((nt, H), np.nan, np.float32)]
        known = [P["cal"]] + ([P["nwp"]] if cfg.get("nwp") else [])
        for K in known:
            blocks_c.append(K[lo:hi].T); blocks_f.append(K[hi:hi + H].T)
        if cfg.get("era5"):
            blocks_c.append(P["era5"][lo:hi].T); blocks_f.append(np.full((P["era5"].shape[1], H), np.nan, np.float32))
        c = np.concatenate(blocks_c, 0); f = np.concatenate(blocks_f, 0)
        ctx.append(c); fcov.append(f)
        if with_target:
            t = np.full_like(f, np.nan); t[:nt] = P["tgt"][hi:hi + H].T
            ftgt.append(t)
        gid.append(np.full(c.shape[0], b))
    out = {"context": torch.from_numpy(np.concatenate(ctx, 0)),
           "future_covariates": torch.from_numpy(np.concatenate(fcov, 0)),
           "group_ids": torch.from_numpy(np.concatenate(gid, 0)).long(),
           "n_series": ctx[0].shape[0], "n_targets": nt}
    if with_target:
        out["future_target"] = torch.from_numpy(np.concatenate(ftgt, 0))
    return out


def quantile_idx(model):
    q = list(model.chronos_config.quantiles)
    near = lambda x: int(np.argmin(np.abs(np.array(q) - x)))
    return q, near(0.5), near(0.1), near(0.9)


@torch.no_grad()
def predict_rows(model, s, rows, cfg, device, groups_per_batch=8, use_amp=False):
    """M2-compatible prediction dict for the anchor rows (must be sorted by gidx)."""
    model.eval()
    P = prep_arrays(s); N = P["N"]
    q, i50, i10, i90 = quantile_idx(model)
    hidx = np.array(HORIZON_STEPS) - 1
    nop = int(np.ceil(PRED_LEN / model.chronos_config.output_patch_size))
    cut = np.sort(rows["gidx"].unique())
    res = {}
    for a in range(0, len(cut), groups_per_batch):
        gs = cut[a:a + groups_per_batch]
        bt = build_batch(s, gs, cfg)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(context=bt["context"].to(device), group_ids=bt["group_ids"].to(device),
                        future_covariates=bt["future_covariates"].to(device), num_output_patches=nop)
        qp = out.quantile_preds.float()[:, :, hidx].cpu().numpy()  # (B*G, Q, 6)
        G = bt["n_series"]
        for b, g in enumerate(gs):
            res[g] = qp[b * G: b * G + bt["n_targets"]].reshape(len(VARS), N, len(q), N_H)
    R = len(rows)
    out = {k: np.empty((R, N_H), np.float32) for k in ("ws_mu", "ws_sig", "sin", "cos", "ti", "tp")}
    g_arr, t_arr = rows["gidx"].values, rows["tidx"].values
    for r in range(R):
        Q = res[g_arr[r]][:, t_arr[r]]  # (5, Q, 6)
        out["ws_mu"][r] = np.clip(Q[0, i50], 0, 35)
        out["ws_sig"][r] = np.clip((Q[0, i90] - Q[0, i10]) / 2.5631, 0.05, 10)
        sn, cs = Q[1, i50], Q[2, i50]
        nrm = np.sqrt(sn ** 2 + cs ** 2) + 1e-8
        out["sin"][r], out["cos"][r] = sn / nrm, cs / nrm
        out["ti"][r] = np.clip(Q[3, i50], 0, 1)
        out["tp"][r] = Q[4, i50]
    return out


def load_chronos2(name, device):
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained(name, device_map=str(device), torch_dtype=torch.float32)
    return pipe.model
