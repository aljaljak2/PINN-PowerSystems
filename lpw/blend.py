"""Per-horizon, per-variable convex blending of forecasters, fitted on 2021 validation rows only."""
import numpy as np

KEYS = ("ws_mu", "sin", "cos", "ti", "tp")


def fit_weights(preds, y, grid=np.linspace(0, 1, 21)):
    """preds: list of 2 prediction dicts on the same (val) rows; y: dict of targets (ws, wd, ti, tp) (R, 6).
    Returns weights w[key][h] for preds[0] (1-w for preds[1])."""
    wr = np.deg2rad(y["wd"])
    tgt = {"ws_mu": y["ws"], "sin": np.sin(wr), "cos": np.cos(wr), "ti": y["ti"], "tp": y["tp"]}
    W = {}
    for k in KEYS:
        W[k] = np.zeros(preds[0][k].shape[1])
        for h in range(preds[0][k].shape[1]):
            m = np.isfinite(tgt[k][:, h])
            errs = [np.mean((tgt[k][m, h] - (w * preds[0][k][m, h] + (1 - w) * preds[1][k][m, h])) ** 2) for w in grid]
            W[k][h] = grid[int(np.argmin(errs))]
    # ws sigma: fit a per-horizon scale on the blended mean so that the Gaussian NLL is minimal
    mu = W["ws_mu"][None, :] * preds[0]["ws_mu"] + (1 - W["ws_mu"][None, :]) * preds[1]["ws_mu"]
    res = y["ws"] - mu
    W["ws_sig"] = np.array([np.sqrt(np.nanmean(res[:, h] ** 2)) for h in range(res.shape[1])])
    return W


def apply(preds, W, sig_mode="blend"):
    out = {}
    for k in KEYS:
        out[k] = W[k][None, :] * preds[0][k] + (1 - W[k][None, :]) * preds[1][k]
    n = np.sqrt(out["sin"] ** 2 + out["cos"] ** 2) + 1e-8
    out["sin"], out["cos"] = out["sin"] / n, out["cos"] / n
    if sig_mode == "blend":
        w = W["ws_mu"][None, :]
        out["ws_sig"] = w * preds[0]["ws_sig"] + (1 - w) * preds[1]["ws_sig"]
    else:  # constant per-horizon val residual std
        out["ws_sig"] = np.repeat(W["ws_sig"][None, :], len(out["ws_mu"]), 0)
    return out
