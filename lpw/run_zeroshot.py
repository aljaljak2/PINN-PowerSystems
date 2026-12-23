"""Zero-shot Chronos-2 vs M2 v5 / persistence on a common sub-sample of test cutoffs.
   python -m lpw.run_zeroshot --n_cut 1500 --variants ..."""
import os, time, argparse, json
import numpy as np, pandas as pd, torch
from .farm import build_state, test_rows, W
from .models import M1Wrapper, load_m2
from .evaluate import score, persistence, persistence_sigma, m2_predict
from .c2 import predict_rows, load_chronos2

ap = argparse.ArgumentParser()
ap.add_argument("--n_cut", type=int, default=1500)
ap.add_argument("--farms", default="penmanshiel,kelmarsh")
ap.add_argument("--variants", default="amazon/chronos-2|512|cal")   # model|L|covs(cal,nwp,era5) ; comma separated
ap.add_argument("--gpb", type=int, default=8)
ap.add_argument("--baselines", type=int, default=1)
ap.add_argument("--tag", default="zs")
ap.add_argument("--split", default="test")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
dev = torch.device("cuda")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
COLS = ["model", "H", "ws_RMSE", "ws_NLL", "wd_MAE", "ti_RMSE", "tp_RMSE", "Pow_UT", "NLL_UT", "1s_UT"]
models = {}
for farm in a.farms.split(","):
    s = build_state(farm); m1 = M1Wrapper(farm, dev)
    rows = test_rows(s, n_cutoffs=a.n_cut, seed=a.seed, split=a.split)
    print(f"\n######## {farm}: {rows.gidx.nunique()} cutoffs, {len(rows):,} rows", flush=True)
    res = []
    if a.baselines:
        for tag in ["causal", "real_nwp"]:
            m2, ck = load_m2(farm, dev, tag)
            res.append(score(s, rows, m2_predict(s, rows, m2, ck, dev), m1, f"M2v5_{tag}"))
        res.append(score(s, rows, persistence(rows, persistence_sigma(s)), m1, "persistence"))
    for v in a.variants.split(","):
        name, L, covs = v.split("|")
        cfg = {"L": int(L), "nwp": "nwp" in covs, "era5": "era5" in covs}
        if name not in models:
            models[name] = load_chronos2(name, dev)
        t0 = time.time()
        pred = predict_rows(models[name], s, rows, cfg, dev, groups_per_batch=a.gpb)
        dt = time.time() - t0
        lab = f"{os.path.basename(name.rstrip('/'))}|{L}|{covs}"
        res.append(score(s, rows, pred, m1, lab))
        print(f"  {lab}: {dt:.0f}s ({1000*dt/rows.gidx.nunique():.0f} ms/cutoff)", flush=True)
    df = pd.concat(res)
    df.to_csv(f"{W}/results/{farm}_{a.tag}.csv", index=False)
    print(df[COLS].round(3).to_string(index=False), flush=True)
    piv = df.pivot(index="model", columns="H", values="Pow_UT")[["10m", "30m", "1h", "2h", "3h", "6h"]]
    print("\nPow_UT (kW RMSE through M1):\n", piv.round(1).to_string(), flush=True)
