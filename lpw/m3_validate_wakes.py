"""Does the Model-3 wake engine reproduce the *measured* unsteered wake pattern at our farms?

For 2022+ timestamps with all turbines reporting (4-15 m/s): free stream from measured nacelle speeds
(invert_inflow), then compare per-turbine simulated vs measured
  * normalised speed  ws_i / farm-mean  (spatial wake pattern), and
  * M1-clean power,
against a 'no-wake' engine (wake depth 0, i.e. every turbine sees the same speed).
Skill = 1 - RMSE(engine)/RMSE(no wake). Also reports by wind-direction sector.
"""
import argparse, time
import numpy as np, pandas as pd, torch
from .farm import build_state
from .engine import FarmEngine

ap = argparse.ArgumentParser()
ap.add_argument("--farms", default="penmanshiel,kelmarsh")
ap.add_argument("--n", type=int, default=20000)
a = ap.parse_args()
dev = torch.device("cuda")
rows = []
for farm in a.farms.split(","):
    s = build_state(farm)
    grid = s["grid"]
    ws, wd, ti, tp, pw = s["ws"], s["wd"], s["ti"], s["tp"], s["pv_pow"]
    test = np.asarray(grid.year >= 2022)
    full = np.isfinite(ws).all(1) & np.isfinite(wd).all(1)
    med = np.nanmedian(ws, 1)
    cand = np.flatnonzero(test & full & (med > 4) & (med < 15))
    rng = np.random.default_rng(0)
    g = np.sort(rng.choice(cand, min(a.n, len(cand)), replace=False))
    T = lambda v: torch.tensor(np.asarray(v, np.float32), device=dev)
    wr = np.deg2rad(wd[g])
    wd_f = (np.degrees(np.arctan2(np.sin(wr).mean(1), np.cos(wr).mean(1))) % 360).astype(np.float32)
    ti_f = np.clip(np.nan_to_num(np.nanmedian(ti[g], 1), nan=0.08), 0.02, 0.4)
    tp_f = np.nan_to_num(np.nanmean(tp[g], 1), nan=10.0)
    ts = grid[g]
    hr = ts.hour + ts.minute / 60
    cal = np.stack([np.sin(2 * np.pi * (ts.month - 1) / 12), np.cos(2 * np.pi * (ts.month - 1) / 12),
                    np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)], 1)
    e5 = s["era5_m1_raw"][g]
    res = {}
    for name, amp in [("engine", 1.0), ("no_wake", 0.0)]:
        eng = FarmEngine(farm, s, dev, amp_scale=amp)
        U, P = [], []
        with torch.no_grad():
            for i in range(0, len(g), 4096):
                sl = slice(i, i + 4096)
                u_inf = eng.invert_inflow(T(ws[g][sl]), T(wd_f[sl]), T(ti_f[sl]))
                z = torch.zeros(len(u_inf), eng.N, device=dev)
                loc, _, _ = eng.local(u_inf, T(wd_f[sl]), T(ti_f[sl]), z)
                p = eng.power(u_inf, T(wd_f[sl]), T(ti_f[sl]), T(tp_f[sl]), T(cal[sl]), T(np.nan_to_num(e5[sl])), z)
                U.append(loc.cpu().numpy()); P.append(p.cpu().numpy())
        res[name] = (np.concatenate(U), np.concatenate(P))
    meas_n = ws[g] / ws[g].mean(1, keepdims=True)
    sec = (wd_f // 30 * 30).astype(int)
    pmask = np.isfinite(pw[g])
    for name, (U, P) in res.items():
        sim_n = U / U.mean(1, keepdims=True)
        e_ws = (sim_n - meas_n) ** 2
        e_p = np.where(pmask, (P - np.nan_to_num(pw[g])) ** 2, np.nan)
        rows.append(dict(farm=farm, model=name, sector="all", n=len(g),
                         ws_pattern_RMSE=np.sqrt(e_ws.mean()), power_RMSE=np.sqrt(np.nanmean(e_p)),
                         farm_power_bias=np.nanmean(np.where(pmask, P - pw[g], np.nan))))
        for sc in np.unique(sec):
            m = sec == sc
            rows.append(dict(farm=farm, model=name, sector=int(sc), n=int(m.sum()),
                             ws_pattern_RMSE=np.sqrt(e_ws[m].mean()), power_RMSE=np.sqrt(np.nanmean(e_p[m])),
                             farm_power_bias=np.nanmean(np.where(pmask[m], P[m] - pw[g][m], np.nan))))
df = pd.DataFrame(rows)
pv = df.pivot_table(index=["farm", "sector"], columns="model", values=["ws_pattern_RMSE", "power_RMSE"])
pv[("skill", "ws_pattern")] = 1 - pv[("ws_pattern_RMSE", "engine")] / pv[("ws_pattern_RMSE", "no_wake")]
pv[("skill", "power")] = 1 - pv[("power_RMSE", "engine")] / pv[("power_RMSE", "no_wake")]
pd.set_option("display.width", 220)
print(pv.round(4).to_string())
print(df[df.sector == "all"].round(4).to_string(index=False))
