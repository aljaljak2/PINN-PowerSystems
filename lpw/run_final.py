"""Final test-set comparison (2022-2024) on a common sub-sample of cutoffs, all scored through frozen M1 v3.
Blends are fitted on 2021 validation rows only and then applied unchanged to test.

  python -m lpw.run_final --chronos "ft_nwp|kaggle/working/models/chronos_ft_small_nwp_w/best|512|cal+nwp+era5" \
                          --blend "ft_nwp+M2v5_real_nwp"
"""
import os, time, argparse, json
import numpy as np, pandas as pd, torch
from .farm import build_state, test_rows, targets, W, HORIZONS
from .models import M1Wrapper, load_m2
from .evaluate import score, persistence, persistence_sigma, m2_predict
from .c2 import predict_rows, load_chronos2
from . import blend as B

ap = argparse.ArgumentParser()
ap.add_argument("--chronos", default="", help="label|path_or_hub_id|L|covs ; comma separated")
ap.add_argument("--blend", default="", help="labelA+labelB ; comma separated (weights fitted on val)")
ap.add_argument("--n_cut", type=int, default=1500)
ap.add_argument("--val_cut", type=int, default=250)
ap.add_argument("--farms", default="penmanshiel,kelmarsh")
ap.add_argument("--tag", default="final")
a = ap.parse_args()
dev = torch.device("cuda")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
specs = [c.split("|") for c in a.chronos.split(",") if c]
models = {}
allres = []
for farm in a.farms.split(","):
    s = build_state(farm); m1 = M1Wrapper(farm, dev)
    R = {"test": test_rows(s, n_cutoffs=a.n_cut, seed=0, split="test"),
         "val": test_rows(s, n_cutoffs=a.val_cut, seed=123, split="val")}
    P = {sp: {} for sp in R}
    for sp, rows in R.items():
        for tag in ["causal", "real_nwp"]:
            m2, ck = load_m2(farm, dev, tag)
            P[sp][f"M2v5_{tag}"] = m2_predict(s, rows, m2, ck, dev)
        P[sp]["persistence"] = persistence(rows, persistence_sigma(s))
        for lab, path, L, covs in specs:
            if path not in models:
                models[path] = load_chronos2(path, dev)
            cfg = {"L": int(L), "nwp": "nwp" in covs, "era5": "era5" in covs}
            t0 = time.time()
            P[sp][lab] = predict_rows(models[path], s, rows, cfg, dev, groups_per_batch=4)
            print(f"[{farm}/{sp}] {lab}: {time.time()-t0:.0f}s", flush=True)
    weights = {}
    for bl in [b for b in a.blend.split(",") if b]:
        A_, B_ = bl.split("+")
        Wt = B.fit_weights([P["val"][A_], P["val"][B_]], targets(R["val"]))
        weights[bl] = {k: np.round(v, 2).tolist() for k, v in Wt.items()}
        P["test"][bl] = B.apply([P["test"][A_], P["test"][B_]], Wt)
    res = pd.concat([score(s, R["test"], p, m1, name) for name, p in P["test"].items()])
    res.insert(0, "farm", farm)
    allres.append(res)
    print(f"\n######## {farm} TEST ({R['test'].gidx.nunique()} cutoffs, {len(R['test']):,} rows)")
    print("blend weights (share of first model per horizon):", json.dumps(weights))
    print(res.pivot(index="model", columns="H", values="Pow_UT")[HORIZONS].assign(mean=lambda d: d.mean(1)).round(1).sort_values("mean").to_string())
    print(res.pivot(index="model", columns="H", values="ws_RMSE")[HORIZONS].round(3).to_string())
df = pd.concat(allres)
os.makedirs(f"{W}/results", exist_ok=True)
df.to_csv(f"{W}/results/final_{a.tag}.csv", index=False)
print("\n== mean Pow_UT over horizons and farms ==")
print(df.groupby("model")[["Pow_UT", "ws_RMSE", "wd_MAE", "NLL_UT"]].mean().sort_values("Pow_UT").round(3).to_string())
