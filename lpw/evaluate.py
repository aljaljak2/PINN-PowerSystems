"""Scoring identical to eval_test() of the M2 v5-OPT cells, plus a few extra columns.

A forecaster returns, for R anchor rows (one row = turbine i at cutoff gidx) and the 6 horizons:
  ws_mu, ws_sig, sin, cos, ti, tp   each (R, 6)
The decisive metric for the project is Pow_UT: forecast inputs -> frozen M1 v3 (5-pt Gauss-Hermite
over the ws uncertainty) -> RMSE vs the measured (M1-clean) power at t+h.
"""
import math
import numpy as np, pandas as pd
import torch

from .farm import HORIZONS, HORIZON_STEPS, N_H, M2_FEATS, anc_pack, targets
from .models import HORIZON_HRS

HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
gx5, gw5 = np.polynomial.hermite.hermgauss(5)
GH5_Z, GH5_W = (gx5 * np.sqrt(2.0)).astype(np.float32), (gw5 / np.sqrt(np.pi)).astype(np.float32)


def circ(a):
    return (a + 180.0) % 360.0 - 180.0


def future_hour(rows):
    dphi = np.array([2 * np.pi * h / 24.0 for h in HORIZON_HRS], dtype=np.float32)[None, :]
    hs0, hc0 = rows["h_sin"].values[:, None].astype(np.float32), rows["h_cos"].values[:, None].astype(np.float32)
    return hs0 * np.cos(dphi) + hc0 * np.sin(dphi), hc0 * np.cos(dphi) - hs0 * np.sin(dphi)


def score(s, rows, pred, m1, name="", bs=16384):
    dev = m1.device
    y = targets(rows)
    anc = torch.tensor(anc_pack(rows), device=dev)
    gidx = rows["gidx"].values
    turb = rows["turbine"].values
    tidx1 = torch.tensor(np.array([m1.turb_to_idx[int(t)] for t in turb]), device=dev)
    tcol = rows["tidx"].values
    p_now = s["pv_pow"][gidx, tcol]
    hsf, hcf = future_hour(rows)
    p_wd = np.rad2deg(np.arctan2(pred["sin"], pred["cos"])) % 360.0
    e5_all = torch.tensor(s["era5_m1_raw"][gidx], device=dev)
    out = []
    for k, lbl in enumerate(HORIZONS):
        m = np.isfinite(y["ws"][:, k]) & np.isfinite(y["wd"][:, k]) & np.isfinite(y["ti"][:, k]) & np.isfinite(y["tp"][:, k])
        ew = y["ws"][m, k] - pred["ws_mu"][m, k]; sw = pred["ws_sig"][m, k]
        p_th = s["pv_pow"][gidx + HORIZON_STEPS[k], tcol]
        ok = np.flatnonzero(np.isfinite(p_th) & np.isfinite(p_now))
        mu_n = np.empty((len(ok), 5), np.float32); sig_n = np.empty((len(ok), 5), np.float32)
        T = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)
        for qi, zq in enumerate(GH5_Z):
            wsq = np.clip(pred["ws_mu"][ok, k] + float(zq) * pred["ws_sig"][ok, k], 0.0, 35.0)
            for a in range(0, len(ok), bs):
                ii = ok[a:a + bs]
                pm, ps = m1.power(T(wsq[a:a + bs]), T(pred["sin"][ii, k]), T(pred["cos"][ii, k]), T(pred["tp"][ii, k]),
                                  T(pred["ti"][ii, k]), T(hsf[ii, k]), T(hcf[ii, k]), anc[ii], tidx1[ii], e5_all[ii])
                mu_n[a:a + bs, qi], sig_n[a:a + bs, qi] = pm.cpu().numpy(), ps.cpu().numpy()
        put_m = (mu_n * GH5_W[None, :]).sum(1)
        put_s = np.maximum(np.sqrt(((sig_n ** 2 + (mu_n - put_m[:, None]) ** 2) * GH5_W[None, :]).sum(1)), 3.0)
        eu = p_th[ok] - put_m
        mt = np.isfinite(y["ti"][:, k]); mp = np.isfinite(y["tp"][:, k])
        out.append({
            "model": name, "H": lbl,
            "ws_RMSE": float(np.sqrt(np.mean(ew ** 2))), "ws_MAE": float(np.mean(np.abs(ew))),
            "ws_NLL": float(np.mean(np.log(sw) + 0.5 * (ew / sw) ** 2) + HALF_LOG_2PI),
            "1sig": float((np.abs(ew) / sw < 1.0).mean()),
            "wd_MAE": float(np.mean(np.abs(circ(y["wd"][m, k] - p_wd[m, k])))),
            "ti_RMSE": float(np.sqrt(np.mean((y["ti"][mt, k] - pred["ti"][mt, k]) ** 2))),
            "tp_RMSE": float(np.sqrt(np.mean((y["tp"][mp, k] - pred["tp"][mp, k]) ** 2))),
            "Pow_UT": float(np.sqrt(np.mean(eu ** 2))),
            "Pow_MAE": float(np.mean(np.abs(eu))),
            "NLL_UT": float(np.mean(np.log(put_s) + 0.5 * (eu / put_s) ** 2) + HALF_LOG_2PI),
            "1s_UT": float((np.abs(eu) / put_s < 1.0).mean()),
            "n_ws": int(m.sum()), "n_pow": int(len(ok)),
        })
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- simple forecasters
def oracle(rows):
    """True future inputs (upper bound on what any input forecaster can give M1)."""
    y = targets(rows)
    wr = np.deg2rad(y["wd"])
    p = {"ws_mu": y["ws"], "ws_sig": np.full_like(y["ws"], 0.05), "sin": np.sin(wr), "cos": np.cos(wr), "ti": y["ti"], "tp": y["tp"]}
    # fill NaNs with persistence so rows with partial targets still produce numbers
    per = persistence(rows, None)
    return {k: np.where(np.isfinite(v), v, per[k]) for k, v in p.items()}


def persistence(rows, sig_ws=None):
    R = len(rows)
    rep = lambda c: np.repeat(rows[c].values[:, None].astype(np.float32), N_H, 1)
    sig = np.ones((R, N_H), np.float32) if sig_ws is None else np.repeat(np.asarray(sig_ws, np.float32)[None, :], R, 0)
    return {"ws_mu": rep("ws_0"), "ws_sig": sig, "sin": rep("sin_0"), "cos": rep("cos_0"), "ti": rep("ti_0"), "tp": rep("tp_0")}


def persistence_sigma(s):
    """Per-horizon persistence error std estimated on 2021 (validation) rows."""
    v = s["m2"][s["m2"]["year"] == 2021]
    y = targets(v)
    return np.array([np.nanstd(y["ws"][:, k] - v["ws_0"].values) for k in range(N_H)], np.float32)


@torch.no_grad()
def m2_predict(s, rows, m2, ck, device, bs=16384):
    X = ((rows[M2_FEATS].values - ck["scaler_mean"]) / ck["scaler_scale"]).astype(np.float32)
    E = ((s["era5_c_raw"] - ck["era5_c_mean"]) / ck["era5_c_scale"]).astype(np.float32)
    anc = anc_pack(rows)
    gidx = rows["gidx"].values; tidx = rows["tidx"].values
    off = np.arange(-35, 1)
    out = {k: np.empty((len(rows), N_H), np.float32) for k in ("ws_mu", "ws_sig", "sin", "cos", "ti", "tp")}
    use_nwp = ck["use_real_nwp"]
    if use_nwp:
        nwp = s["nwp_raw"]
        nwp_f = pd.DataFrame(nwp).ffill().bfill().values.astype(np.float32)
        nwp_sc = ((nwp_f - ck["nwp_mean"]) / ck["nwp_scale"]).astype(np.float32)
    for a in range(0, len(rows), bs):
        sl = slice(a, a + bs)
        g = gidx[sl]; t = tidx[sl]
        xseq = s["grid_seq"][g[:, None] + off[None, :], t[:, None]]
        T = lambda z: torch.tensor(z, device=device)
        x_nwp = r_nwp = None
        if use_nwp:
            hh = g[:, None] + np.array([1, 3, 6, 12, 18, 36])[None, :]
            x_nwp, r_nwp = T(nwp_sc[hh]), T(nwp_f[hh][:, :, :4])
        (mw, sw), (sn, cs, _), (mti, _), (mtp, _), _ = m2(T(X[sl]), T(E[g]), T(xseq), T(anc[sl]), T(t), x_nwp, r_nwp)
        for k, v in zip(("ws_mu", "ws_sig", "sin", "cos", "ti", "tp"), (mw, sw, sn, cs, mti, mtp)):
            out[k][sl] = v.cpu().numpy()
    return out
