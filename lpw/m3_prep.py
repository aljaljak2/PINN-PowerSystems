"""Model 3 data prep: random contiguous 24 h windows (val 2021 / test 2022+), and for every 10-min decision
time g in them the per-turbine inputs a controller could see:
  meas0      measured ws/wd/ti/tp at g                                  (B, N)
  real       measured ws/wd/ti/tp at g+1..g+K  (ground truth inflow)     (B, K, N)
  fc_m2      M2 v5 real-NWP forecast for steps 1..K (10m/30m/1h + interp) (B, K, N)
  fc_c2      fine-tuned Chronos-2-small + NWP forecast for steps 1..K     (B, K, N)
  cal, e5    calendar (msin, mcos, hsin, hcos) and ERA5 M1 inputs at g+1..g+K
Saved to {W}/cache/m3_{farm}_{split}.npz.
"""
import os, time, argparse
import numpy as np, pandas as pd, torch
from .farm import build_state, W
from .models import load_m2
from .evaluate import m2_predict
from .c2 import build_batch, quantile_idx, load_chronos2, VARS

ap = argparse.ArgumentParser()
ap.add_argument("--farms", default="penmanshiel,kelmarsh")
ap.add_argument("--n_win", default="test:200,val:80")
ap.add_argument("--win_len", type=int, default=144)
ap.add_argument("--K", type=int, default=6)
ap.add_argument("--chronos", default="kaggle/working/models/chronos_ft_small_nwp_lr1e5/best")
ap.add_argument("--gpb", type=int, default=4)
a = ap.parse_args()
dev = torch.device("cuda")
K = a.K
c2m = load_chronos2(a.chronos, dev)
q, i50, i10, i90 = quantile_idx(c2m)
cfg = {"L": 512, "nwp": True, "era5": True}

for farm in a.farms.split(","):
    s = build_state(farm)
    grid = s["grid"]; Tn = len(grid); N = len(s["turbines"])
    yr = np.asarray(grid.year)
    for spec in a.n_win.split(","):
        split, nw = spec.split(":"); nw = int(nw)
        t0 = time.time()
        inside = (yr >= 2022) if split == "test" else (yr == 2021)
        valid = np.isfinite(s["ws"]).sum(1) >= N - 2
        starts = np.flatnonzero(inside[:-a.win_len - K - 1])
        starts = starts[(starts > 2100)]
        rng = np.random.default_rng(7 if split == "test" else 8)
        rng.shuffle(starts)
        chosen = []
        for st in starts:
            if len(chosen) >= nw: break
            if not inside[st + a.win_len + K]: continue
            if valid[st:st + a.win_len + K].mean() < 0.8: continue
            if any(abs(st - c) < a.win_len for c in chosen): continue
            chosen.append(st)
        chosen = np.sort(np.array(chosen))
        G = (chosen[:, None] + np.arange(a.win_len)[None, :])  # (nW, L)
        g = G.ravel()
        kk = np.arange(1, K + 1)
        gk = g[:, None] + kk[None, :]
        out = dict(windows=chosen, G=G)
        for v in ["ws", "wd", "ti", "tp"]:
            out[f"meas0_{v}"] = s[v][g]
            out[f"real_{v}"] = s[v][gk]
        ts = grid[gk.ravel()]
        hr = ts.hour + ts.minute / 60
        out["cal"] = np.stack([np.sin(2 * np.pi * (ts.month - 1) / 12), np.cos(2 * np.pi * (ts.month - 1) / 12),
                               np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)], 1).reshape(len(g), K, 4).astype(np.float32)
        out["e5"] = s["era5_m1_raw"][gk]
        out["pow_real"] = s["pv_pow"][gk]

        # ---- M2 v5 real-NWP (horizons 10m, 30m, 1h -> steps 1..6 by linear interpolation)
        m2, ck = load_m2(farm, dev, "real_nwp")
        rows = s["m2"][s["m2"]["gidx"].isin(set(g.tolist()))].sort_values(["gidx", "tidx"]).reset_index(drop=True)
        P = m2_predict(s, rows, m2, ck, dev)
        pos = pd.Series(np.arange(len(g)), index=g)
        bi, ti_ = pos[rows["gidx"].values].values, rows["tidx"].values
        hsteps = np.array([1, 3, 6])
        for key in ["ws_mu", "ws_sig", "sin", "cos", "ti", "tp"]:
            arr = np.full((len(g), 3, N), np.nan, np.float32)
            arr[bi, :, ti_] = P[key][:, :3]
            full = np.empty((len(g), K, N), np.float32)
            for j, st in enumerate(kk):
                x = np.interp(st, hsteps, np.arange(3))
                lo = int(np.floor(x)); hi = min(lo + 1, 2); f = x - lo
                full[:, j] = (1 - f) * arr[:, lo] + f * arr[:, hi]
            out[f"m2_{key}"] = full
        n = np.sqrt(out["m2_sin"] ** 2 + out["m2_cos"] ** 2) + 1e-8
        out["m2_sin"] /= n; out["m2_cos"] /= n
        print(f"[{farm}/{split}] {len(chosen)} windows, {len(g):,} decision times; M2 rows {len(rows):,} ({time.time()-t0:.0f}s)", flush=True)

        # ---- fine-tuned Chronos-2 (steps 1..K, all turbines)
        Qs = np.empty((len(g), len(VARS), N, 3, K), np.float32)
        nop = int(np.ceil(36 / c2m.chronos_config.output_patch_size))  # same 36-step setup as in fine-tuning/eval
        with torch.no_grad():
            for i in range(0, len(g), a.gpb):
                gs = g[i:i + a.gpb]
                bt = build_batch(s, gs, cfg)
                o = c2m(context=bt["context"].to(dev), group_ids=bt["group_ids"].to(dev),
                        future_covariates=bt["future_covariates"][:, :].to(dev), num_output_patches=nop)
                qp = o.quantile_preds.float()[:, [i10, i50, i90], :K].cpu().numpy()
                G_ = bt["n_series"]
                for b in range(len(gs)):
                    Qs[i + b] = qp[b * G_: b * G_ + bt["n_targets"]].reshape(len(VARS), N, 3, K)
                if i % 4000 == 0:
                    print(f"   chronos {i}/{len(g)} {time.time()-t0:.0f}s", flush=True)
        tr = lambda x: np.moveaxis(x, -1, 1)  # (B, N, K) -> (B, K, N)
        out["c2_ws_mu"] = tr(np.clip(Qs[:, 0, :, 1], 0, 35))
        out["c2_ws_sig"] = tr(np.clip((Qs[:, 0, :, 2] - Qs[:, 0, :, 0]) / 2.5631, 0.05, 10))
        sn, cs = Qs[:, 1, :, 1], Qs[:, 2, :, 1]
        nr = np.sqrt(sn ** 2 + cs ** 2) + 1e-8
        out["c2_sin"], out["c2_cos"] = tr(sn / nr), tr(cs / nr)
        out["c2_ti"] = tr(np.clip(Qs[:, 3, :, 1], 0, 1))
        out["c2_tp"] = tr(Qs[:, 4, :, 1])
        fp = os.path.join(W, "cache", f"m3_{farm}_{split}.npz")
        np.savez_compressed(fp, **out)
        print(f"[{farm}/{split}] saved {fp} ({time.time()-t0:.0f}s)", flush=True)
