"""Re-calibrate the Model-3 wake engine's wake depth / expansion on each farm's own unsteered SCADA.

Fitted (train <= 2020): ka, kb (expansion vs TI), eps0 (initial width), amp (deficit scale), wd_bias (farm
northing offset) + a static per-turbine anemometer bias. Steering parameters (deflection c_defl, Ct-yaw
exponent, vane mapping) cannot be identified without steering data and stay at the SMARTEOLE values.
Target: normalised nacelle speed pattern ws_i / farm mean. Reports skill vs a no-wake engine (same bias terms)
on 2021 (val) and 2022+ (test); saves models/m3_wake_calib_{farm}.pt.
"""
import argparse, os
import numpy as np, pandas as pd, torch
from .farm import build_state, W
from .engine import FarmEngine

ap = argparse.ArgumentParser()
ap.add_argument("--farms", default="penmanshiel,kelmarsh")
ap.add_argument("--steps", type=int, default=400)
a = ap.parse_args()
dev = torch.device("cuda")
T = lambda v: torch.tensor(np.asarray(v, np.float32), device=dev)


def sample(s, mask, n, seed):
    ws = s["ws"]; med = np.nanmedian(ws, 1)
    nv = np.isfinite(ws).sum(1)
    c = np.flatnonzero(mask & (nv >= ws.shape[1] - 2) & (np.isfinite(s["wd"]).sum(1) >= ws.shape[1] - 2) & (med > 4) & (med < 15))
    print(f"  {mask.sum()} grid pts -> {len(c)} candidates", flush=True)
    g = np.sort(np.random.default_rng(seed).choice(c, min(n, len(c)), replace=False))
    wr = np.deg2rad(s["wd"][g])
    wd = (np.degrees(np.arctan2(np.nanmean(np.sin(wr), 1), np.nanmean(np.cos(wr), 1))) % 360)
    ti = np.clip(np.nan_to_num(np.nanmedian(s["ti"][g], 1), nan=0.08), 0.02, 0.4)
    obs = ws[g]
    return dict(ws=T(obs), wd=T(wd), ti=T(ti), tgt=T(obs / np.nanmean(obs, 1, keepdims=True)))


def pattern(eng, d, idx=None):
    sl = slice(None) if idx is None else idx
    with torch.no_grad():
        u = eng.invert_inflow(d["ws"][sl], d["wd"][sl], d["ti"][sl])
    loc, _, _ = eng.local(u, d["wd"][sl], d["ti"][sl], torch.zeros(len(u), eng.N, device=dev))
    ok = torch.isfinite(d["ws"][sl])
    return loc / (torch.where(ok, loc, 0).sum(1, keepdim=True) / ok.sum(1, keepdim=True))


out = []
for farm in a.farms.split(","):
    s = build_state(farm)
    yr = np.asarray(s["grid"].year)
    D = {k: sample(s, m, n, sd) for k, m, n, sd in [("train", yr <= 2020, 60000, 0), ("val", yr == 2021, 15000, 1), ("test", yr >= 2022, 30000, 2)]}
    res = {}
    for mode in ["no_wake", "smarteole", "farm_calib"]:
        eng = FarmEngine(farm, s, dev, use_farm_calib=False, amp_scale=0.0 if mode == "no_wake" else 1.0)
        bias = torch.zeros(eng.N, device=dev, requires_grad=True)
        if mode == "farm_calib":
            lka = torch.tensor(np.log(eng.KA), device=dev, requires_grad=True)
            lkb = torch.tensor(np.log(max(eng.KB, 1e-3)), device=dev, requires_grad=True)
            leps = torch.tensor(np.log(eng.EPS0), device=dev, requires_grad=True)
            lamp = torch.tensor(0.0, device=dev, requires_grad=True)
            wdb = torch.tensor(0.0, device=dev, requires_grad=True)
            phys = [lka, lkb, leps, lamp, wdb]
        else:
            phys = []
        opt = torch.optim.Adam([{"params": [bias], "lr": 0.01}, {"params": phys, "lr": 0.03}])
        n = len(D["train"]["ws"])
        for st in range(a.steps):
            if phys:
                eng.KA, eng.KB, eng.EPS0 = lka.exp(), lkb.exp(), leps.exp()
                eng.amp_scale, eng.wd_bias = lamp.exp(), wdb
            idx = torch.randint(0, n, (4096,), device=dev)
            r = pattern(eng, D["train"], idx) + bias - D["train"]["tgt"][idx]
            loss = r[torch.isfinite(r)].pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for sp in ["train", "val", "test"]:
                e = []
                for i in range(0, len(D[sp]["ws"]), 8192):
                    idx = torch.arange(i, min(i + 8192, len(D[sp]["ws"])), device=dev)
                    r = pattern(eng, D[sp], idx) + bias - D[sp]["tgt"][idx]
                    e.append(r[torch.isfinite(r)].pow(2).cpu())
                res[(mode, sp)] = float(torch.cat(e).mean().sqrt())
        if phys:
            prm = dict(ka=float(lka.exp()), kb=float(lkb.exp()), eps0=float(leps.exp()), amp=float(lamp.exp()), wd_bias=float(wdb))
            torch.save(prm, os.path.join(W, "models", f"m3_wake_calib_{farm}.pt"))
            print(farm, "calibrated:", {k: round(v, 4) for k, v in prm.items()}, flush=True)
    for sp in ["train", "val", "test"]:
        nw = res[("no_wake", sp)]
        out.append(dict(farm=farm, split=sp, no_wake=nw, smarteole=res[("smarteole", sp)], farm_calib=res[("farm_calib", sp)],
                        skill_smarteole=1 - res[("smarteole", sp)] / nw, skill_farm_calib=1 - res[("farm_calib", sp)] / nw))
print(pd.DataFrame(out).round(4).to_string(index=False))
