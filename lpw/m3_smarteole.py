"""Steering ground truth: does the Model-3 engine predict the gains measured in the SMARTEOLE wake-steering
campaign (SMV6 yawed by the logged offset, SMV5 downstream; Senvion MM82 = same turbine as Penmanshiel)?

For 10-min bins in 195-240 deg, 4.5-13 m/s, compares steered vs baseline (offset ~0) bins per 3 deg sector:
  measured  (P5 + P6) / (2 * P_ref6)      [P_ref6 = SMV6 expected free-stream power from reference turbines]
  simulated the same ratio from the engine, fed the logged offsets.
Engine variants: SMARTEOLE-calibrated params (team) and the Penmanshiel-farm-calibrated params.
Only the last 40% of the campaign is used (the team calibrated on the first 60%).
"""
import os, zipfile
import numpy as np, pandas as pd, torch
from .farm import build_state, W
from .engine import FarmEngine

dev = torch.device("cuda")
T = lambda v: torch.tensor(np.asarray(v, np.float32), device=dev)
d = pd.read_parquet(os.path.join(W, "parquet/smarteole/smarteole_clean_10min.parquet"))
with zipfile.ZipFile(os.path.join(W, "smarteole/SMARTEOLE-WFC-open-dataset.zip")) as z:
    co = pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith("Coordinates_staticData.csv"))))
co = co[co["Turbine"].str.startswith("SMV")].copy()
co["tid"] = co["Turbine"].str.replace("SMV", "").astype(int)
co = co.sort_values("tid")
xs = (co["X_RGF93"].values - co["X_RGF93"].mean()).astype(np.float32)
ys = (co["Y_RGF93"].values - co["Y_RGF93"].mean()).astype(np.float32)

steer = (d["control_log_offset_active_avg"] > 0.5) & (d["control_log_offset_avg"].abs() >= 5.0)
base = d["control_log_offset_avg"].abs() < 0.5
ok = (d["ws_ntf_6"].between(4.5, 13.0) & d["wd_1237"].between(195, 240) & d[["P_5", "P_6", "P_ref_6", "temp_6", "ti_10min_80"]].notna().all(1)
      & (d["P_ref_6"] > 100) & (steer | base))
d = d[ok].sort_values("time").reset_index(drop=True)
import sys
if "--full" not in sys.argv:
    d = d.iloc[int(0.6 * len(d)):].reset_index(drop=True)
d["is_steer"] = (d["control_log_offset_active_avg"] > 0.5) & (d["control_log_offset_avg"].abs() >= 5.0)
print(f"held-out bins: {len(d)} (steered {int(d.is_steer.sum())}, baseline {int((~d.is_steer).sum())}); "
      f"offset range {d.loc[d.is_steer, 'control_log_offset_avg'].min():.1f}..{d.loc[d.is_steer, 'control_log_offset_avg'].max():.1f} deg")

s_pen = build_state("penmanshiel")
res = {}
for name, kw in [("smarteole_params", dict(use_farm_calib=False)), ("penmanshiel_calib", dict(use_farm_calib=True))]:
    for sign in [+1, -1]:
        e = FarmEngine("penmanshiel", s_pen, dev, **kw)
        e.N = 7
        e.dx = T(xs[:, None] - xs[None, :]); e.dy = T(ys[:, None] - ys[None, :]); e.dz = torch.zeros(7, 7, device=dev)
        e.eye = (1 - torch.eye(7, device=dev)).unsqueeze(0)
        e.wd_bias = 0.0
        # M1 is fed a central Penmanshiel turbine's position/identity (it was never trained on SMARTEOLE positions)
        e.x, e.y, e.e = [torch.full((7,), float(v.mean()), device=dev) for v in (e.x, e.y, e.e)]
        e.tidx1 = torch.full((7,), int(e.tidx1[len(e.tidx1) // 2]), device=dev)
        n = len(d)
        yaw = np.zeros((n, 7), np.float32)
        yaw[:, 5] = sign * np.where(d.is_steer, d["control_log_offset_avg"], 0.0)
        ts = d["time"]
        hr = ts.dt.hour + ts.dt.minute / 60
        cal = np.stack([np.sin(2 * np.pi * (ts.dt.month - 1) / 12), np.cos(2 * np.pi * (ts.dt.month - 1) / 12),
                        np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)], 1)
        rho = 101325 * (1 - 0.0065 * 100 / 288.15) ** 5.25588 / (287.05 * (d["temp_6"].values + 273.15))
        e5 = np.stack([np.full(n, 98000.0), np.full(n, 80.0), d["ws_ntf_6"].values * 1.4, np.full(n, 0.2), np.full(n, 5.0), rho], 1)
        with torch.no_grad():
            p = e.power(T(d["ws_ntf_6"]), T(d["wd_1237"]), T(d["ti_10min_80"].clip(0.03, 0.35)), T(d["temp_6"]), T(cal), T(e5), T(yaw)).cpu().numpy()
            p0 = e.power(T(d["ws_ntf_6"]), T(d["wd_1237"]), T(d["ti_10min_80"].clip(0.03, 0.35)), T(d["temp_6"]), T(cal), T(e5), T(yaw * 0)).cpu().numpy()
        res[(name, sign)] = (p, p0)

d["sec"] = pd.cut(d["wd_1237"], np.arange(195, 241, 3))
rows = []
for sc, g in d.groupby("sec", observed=True):
    b, st = g[~g.is_steer], g[g.is_steer]
    if len(b) < 8 or len(st) < 8:
        continue
    r = lambda x: ((x["P_5"] + x["P_6"]) / (2 * x["P_ref_6"])).mean()
    row = {"sector": str(sc), "n_base": len(b), "n_steer": len(st), "offset": round(st["control_log_offset_avg"].mean(), 1),
           "measured_gain_%": round(100 * (r(st) / r(b) - 1), 2)}
    for (name, sign), (p, p0) in res.items():
        # model-implied gain = same steered bins, simulated with vs without the logged offsets
        idx = st.index.values
        row[f"{name}{'' if sign > 0 else '_flip'}_%"] = round(100 * ((p[idx, 4] + p[idx, 5]).sum() / (p0[idx, 4] + p0[idx, 5]).sum() - 1), 2)
    rows.append(row)
out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(out.to_string(index=False))
w = out["n_steer"]
print("steered-bin weighted mean:", {c: round(float(np.average(out[c], weights=w)), 2) for c in out.columns if c.endswith("%")})
for c in [c for c in out.columns if c.endswith("%") and c != "measured_gain_%"]:
    print(f"  corr(measured, {c}) = {np.corrcoef(out['measured_gain_%'], out[c])[0, 1]:.2f}")
if "--save" in sys.argv:
    out.to_csv(os.path.join(W, "results", "m3_smarteole_sectors" + ("_full" if "--full" in sys.argv else "") + ".csv"), index=False)
