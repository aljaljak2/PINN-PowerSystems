"""
Local GMM fit. Run from repo root:
    ./windfarms/bin/python3 local/gmm.py
Saves: {W}/parquet/train/gmm_models_{farm}.joblib
"""
import os, time
import numpy as np, pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import joblib

W  = os.environ.get("GMM_W", "./kaggle/working")
TS = "Date and time"

GMM_COLS     = ["ws", "sin_wd", "cos_wd", "vane", "temp", "TI", "month_sin", "month_cos", "power_kw"]
GMM_K_GRID   = [int(x) for x in os.environ.get("GMM_K_GRID", "8,16,24,32,48,64").split(",")]
GMM_BIC_SAMPLE = int(os.environ.get("GMM_BIC_SAMPLE", 200_000))
GMM_FIT_SAMPLE = int(os.environ.get("GMM_FIT_SAMPLE", 600_000))
GMM_SEED       = int(os.environ.get("GMM_SEED", 42))

gmm_models = {}

for farm in ["penmanshiel", "kelmarsh"]:
    t0 = time.time()
    d = pd.read_parquet(f"{W}/parquet/train/{farm}_m1_clean.parquet")
    d = d[~d["is_test"]].dropna(subset=GMM_COLS).reset_index(drop=True)
    print(f"\n=== {farm}: {len(d):,} fully-observed train rows available for the GMM fit")

    # quick data sanity: duplicates of all GMM_COLS
    dup = d[GMM_COLS].round(6).duplicated().mean()
    print(f"  duplicate-row fraction: {dup:.4%}")

    fit_sub = d.sample(min(GMM_BIC_SAMPLE, len(d)), random_state=GMM_SEED)
    scaler  = StandardScaler().fit(fit_sub[GMM_COLS])
    Z_sub   = scaler.transform(fit_sub[GMM_COLS]).astype(np.float64)

    bic = {}
    for k in GMM_K_GRID:
        g = GaussianMixture(
            n_components=k, covariance_type="diag",
            reg_covar=1e-3, n_init=3, max_iter=500, tol=1e-3,
            init_params="k-means++", random_state=GMM_SEED,
        ).fit(Z_sub)
        bic[k] = g.bic(Z_sub)
        conv = "OK" if g.n_iter_ < g.max_iter else "NOT CONVERGED"
        print(f"  k={k:>2}  BIC={bic[k]:>14,.0f}  n_iter={g.n_iter_:>3}  "
              f"weights>1%={int((g.weights_>0.01).sum())}/{k}  [{conv}]")
    k_best = min(bic, key=bic.get)
    print(f"  --> selected k={k_best}")

    fit_big = d.sample(min(GMM_FIT_SAMPLE, len(d)), random_state=GMM_SEED)
    Z_big   = scaler.transform(fit_big[GMM_COLS]).astype(np.float64)
    gmm = GaussianMixture(
        n_components=k_best, covariance_type="diag",
        reg_covar=1e-3, n_init=5, max_iter=1000, tol=1e-3,
        init_params="k-means++", random_state=GMM_SEED,
    ).fit(Z_big)
    assert gmm.n_iter_ < gmm.max_iter, f"refit did not converge (n_iter={gmm.n_iter_})"
    print(f"  refit on {len(fit_big):,} rows | n_iter={gmm.n_iter_} | "
          f"components with >1% weight: {(gmm.weights_ > 0.01).sum()}/{k_best}")

    bounds = {
        "ws":        (0.0,  float(np.floor(d["ws"].quantile(0.999)))),
        "sin_wd":    (-1.0, 1.0),   "cos_wd": (-1.0, 1.0),
        "vane":      (-45.0, 45.0),
        "temp":      (float(d["temp"].quantile(0.001)), float(d["temp"].quantile(0.999))),
        "TI":        (0.0, 0.6),
        "month_sin": (-1.0, 1.0),   "month_cos": (-1.0, 1.0),
        "power_kw":  (float(d["power_kw"].quantile(0.001)),
                      float(d["power_kw"].quantile(0.999)) + 60.0),
    }
    gmm_models[farm] = dict(gmm=gmm, scaler=scaler, cols=GMM_COLS, bounds=bounds,
                            k=k_best, n_fit=len(fit_big), seconds=round(time.time()-t0, 1))
    print(f"  fit done in {gmm_models[farm]['seconds']}s")

os.makedirs(f"{W}/parquet/train", exist_ok=True)
for farm, m in gmm_models.items():
    p = f"{W}/parquet/train/gmm_models_{farm}.joblib"
    joblib.dump(m, p, compress=3)
    print(f"saved {farm} GMM (k={m['k']}) -> {p} ({os.path.getsize(p)/1e6:.1f} MB)")