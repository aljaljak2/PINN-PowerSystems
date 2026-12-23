"""Reproduce the recorded M2 v5-OPT test numbers (sanity check of the harness) + persistence + oracle.
   python -m lpw.run_baselines            (from repo root)"""
import os, sys, json, time
import numpy as np, pandas as pd, torch
from .farm import build_state, test_rows, W
from .models import M1Wrapper, load_m2
from .evaluate import score, persistence, persistence_sigma, oracle, m2_predict

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
os.makedirs(f"{W}/results", exist_ok=True)
for farm in ["penmanshiel", "kelmarsh"]:
    t0 = time.time()
    s = build_state(farm)
    m1 = M1Wrapper(farm, dev)
    rows = test_rows(s)
    print(f"\n######## {farm}: {len(rows):,} test rows ({time.time()-t0:.0f}s)")
    res = []
    for tag in ["causal", "real_nwp"]:
        m2, ck = load_m2(farm, dev, tag)
        r = score(s, rows, m2_predict(s, rows, m2, ck, dev), m1, f"M2v5_{tag}")
        res.append(r)
        if tag == "causal":
            rec = pd.DataFrame(ck["results"])[["H", "ws_RMSE", "wd_MAE", "Pow_UT"]].rename(columns=lambda c: c if c == "H" else "rec_" + c)
            print(r[["H", "ws_RMSE", "wd_MAE", "Pow_UT"]].merge(rec, on="H").round(3).to_string(index=False))
    res.append(score(s, rows, persistence(rows, persistence_sigma(s)), m1, "persistence"))
    res.append(score(s, rows, oracle(rows), m1, "oracle_inputs"))
    df = pd.concat(res)
    df.to_csv(f"{W}/results/{farm}_baselines_fulltest.csv", index=False)
    print(df.drop(columns=["n_ws", "n_pow"]).round(3).to_string(index=False))
