"""Evaluate the saved GMMs on held-out test rows. Run from repo root:
    ./windfarms/bin/python3 local/gmm_eval.py
"""
import os
import numpy as np, pandas as pd, joblib
from gmm_use import (impute_posterior_mean, eval_imputation,
                     marginal_sample, eval_distribution)

W          = os.environ.get("GMM_W", "./kaggle/working")
EVAL_N     = int(os.environ.get("GMM_EVAL_N", 20_000))
SAMPLE_N   = int(os.environ.get("GMM_SAMPLE_N", 50_000))

SCENARIOS = {
    "hide_power":     ["power_kw"],
    "hide_power_TI":  ["power_kw", "TI"],
    "hide_3":         ["power_kw", "TI", "vane"],
    "hide_ws_power":  ["ws", "power_kw"],
}

for farm in ["penmanshiel", "kelmarsh"]:
    print(f"\n=== {farm}")
    m = joblib.load(f"{W}/parquet/train/gmm_models_{farm}.joblib")
    gmm, scaler, cols, bounds = m["gmm"], m["scaler"], m["cols"], m["bounds"]
    print(f"  model: k={m['k']}  cov={gmm.covariance_type}  "
          f"n_iter={gmm.n_iter_}  weights>1%={int((gmm.weights_>0.01).sum())}/{gmm.n_components}")

    df = pd.read_parquet(f"{W}/parquet/train/{farm}_m1_clean.parquet")
    d_test = df[df["is_test"]].dropna(subset=cols).reset_index(drop=True)
    d_test = d_test.sample(min(EVAL_N, len(d_test)), random_state=0).reset_index(drop=True)
    print(f"  eval on {len(d_test):,} held-out fully-observed test rows")

    rng = np.random.default_rng(12345)
    for name, hide in SCENARIOS.items():
        obs = [c for c in cols if c not in hide]
        res = eval_imputation(gmm, scaler, d_test, cols, obs, n_samples=50, rng=rng)
        print(f"  [{name}]")
        for c, v in res.items():
            print(f"      {c:<10} RMSE={v['rmse']:>8.4f}  MAE={v['mae']:>8.4f}  "
                  f"cov90={v['cov90']:.3f}")

    synth = marginal_sample(gmm, scaler, cols, n=SAMPLE_N, rng=rng, bounds=bounds)
    dist  = eval_distribution(synth, d_test, cols, rng=rng)
    print("  distribution match (synthetic vs. held-out real):")
    print(f"      energy distance: {dist['energy_distance']:.4f}   (≈0 is good)")
    print(f"      corr Frobenius:  {dist['corr_frobenius']:.4f}")
    print(f"      corr max|Δ|:     {dist['corr_max_abs']:.4f}")
    for k, v in sorted(((k, v) for k, v in dist.items() if k.startswith("ks_")),
                       key=lambda kv: -kv[1]):
        print(f"      {k[3:]:<10} KS={v:.4f}")