"""
Model 3: forecast-driven, uncertainty-aware wake-steering (yaw-offset) controller, evaluated causally.

Every `delta` 10-min steps the controller picks yaw offsets for all turbines (held for `delta` steps) to maximise
  E_q[ mean_k  sum_i P_i(gamma | inflow_k + quadrature noise) ] - lam_yaw*sum(gamma^2) - lam_move*sum((gamma-gamma_prev)^2)
with the farm simulator = wake engine (farm-calibrated) + frozen M1 v3, the inflow for steps k=1..delta taken from
an information source, and the quadrature (3 ws x 5 wd Gauss-Hermite nodes) using that source's error spread,
calibrated on 2021 windows. Sources:
  persistence  measured inputs at decision time   (what a standard look-up-table controller uses)
  m2           team M2 v5 real-NWP forecasts
  c2           fine-tuned Chronos-2-small + NWP forecasts
  blend        per-step/variable convex blend of c2 and m2 (weights fit on 2021)
  oracle       the realised future inflow, no uncertainty (upper bound)
Scoring: the chosen offsets are applied to the *realised* inflow (measured, 2022+ random 24 h windows) and the
simulated farm power is compared with zero offsets. Because there is no steering ground truth at Penmanshiel or
Kelmarsh, the score is re-computed under deliberately mismatched simulators (robustness).
"""
import os, time, argparse, json
import numpy as np, pandas as pd, torch
from .farm import build_state, W
from .engine import FarmEngine

ap = argparse.ArgumentParser()
ap.add_argument("--farm", default="kelmarsh")
ap.add_argument("--delta", type=int, default=1)
ap.add_argument("--sources", default="oracle,persistence,m2,c2,blend")
ap.add_argument("--iters", type=int, default=30)
ap.add_argument("--lam_yaw", type=float, default=0.02)
ap.add_argument("--lam_move", type=float, default=0.05)
ap.add_argument("--max_yaw", type=float, default=20.0)
ap.add_argument("--no_quad", action="store_true", help="ignore forecast uncertainty (point forecast)")
ap.add_argument("--max_windows", type=int, default=0)
ap.add_argument("--yaw_power", default="cos", help="cos = steering only (default) | m1 = also M1's learned vane response")
ap.add_argument("--tag", default="")
a = ap.parse_args()
dev = torch.device("cuda")
torch.manual_seed(0)
farm, DL = a.farm, a.delta
s = build_state(farm)
N = len(s["turbines"])
T = lambda v: torch.tensor(np.asarray(v, np.float32), device=dev)
D = {sp: dict(np.load(os.path.join(W, "cache", f"m3_{farm}_{sp}.npz"))) for sp in ["val", "test"]}
if a.max_windows:
    for sp in D:
        L0 = D[sp]["G"].shape[1]; nw = min(a.max_windows, D[sp]["G"].shape[0])
        for k in list(D[sp]):
            if k not in ("windows", "G"):
                D[sp][k] = D[sp][k][: nw * L0]
        D[sp]["G"] = D[sp]["G"][:nw]
eng = FarmEngine(farm, s, dev)
engines = {"nominal": eng,
           "smarteole_params": FarmEngine(farm, s, dev, use_farm_calib=False),
           "deflection_x0.5": FarmEngine(farm, s, dev, defl_scale=0.5),
           "wake_depth_x0.7": FarmEngine(farm, s, dev, amp_scale=0.7),
           "no_wakes": FarmEngine(farm, s, dev, amp_scale=0.0)}   # gain here = M1's own response to the offset, not steering
for e_ in engines.values():
    e_.yaw_power = a.yaw_power
print(f"[{farm}] yaw power model: {a.yaw_power}")
print(f"[{farm}] wake engine: ka={eng.KA:.3f} kb={eng.KB:.4f} eps0={eng.EPS0:.3f} amp={eng.amp_scale:.2f} wd_bias={eng.wd_bias:.1f}", flush=True)


# ------------------------------------------------------------------ per-turbine inputs of each source (B, K, N)
def per_turbine(d, src, Wb=None):
    K = d["real_ws"].shape[1]
    rep = lambda x: np.repeat(x[:, None, :], K, 1)
    wr0 = np.deg2rad(d["meas0_wd"])
    pers = dict(ws=rep(d["meas0_ws"]), sin=rep(np.sin(wr0)), cos=rep(np.cos(wr0)), ti=rep(d["meas0_ti"]), tp=rep(d["meas0_tp"]))
    if src == "persistence":
        return pers
    if src == "oracle":
        wr = np.deg2rad(d["real_wd"])
        return dict(ws=d["real_ws"], sin=np.sin(wr), cos=np.cos(wr), ti=d["real_ti"], tp=d["real_tp"])
    if src in ("m2", "c2"):
        out = {v: d[f"{src}_{'ws_mu' if v == 'ws' else v}"].copy() for v in ["ws", "sin", "cos", "ti", "tp"]}
        for v in out:  # missing turbine forecast (M2 needs a clean row) -> fall back to that turbine's measurement
            bad = ~np.isfinite(out[v]); out[v][bad] = pers[v][bad]
        return out
    if src == "blend":
        A, B_ = per_turbine(d, "c2"), per_turbine(d, "m2")
        out = {v: Wb[v][None, :, None] * A[v] + (1 - Wb[v][None, :, None]) * B_[v] for v in A}
        n = np.sqrt(out["sin"] ** 2 + out["cos"] ** 2) + 1e-8
        out["sin"] /= n; out["cos"] /= n
        return out
    raise ValueError(src)


def fit_blend(d):
    A, B_, Y = per_turbine(d, "c2"), per_turbine(d, "m2"), per_turbine(d, "oracle")
    Wb = {}
    for v in A:
        Wb[v] = np.zeros(A[v].shape[1])
        for k in range(A[v].shape[1]):
            m = np.isfinite(Y[v][:, k]) & np.isfinite(A[v][:, k]) & np.isfinite(B_[v][:, k])
            errs = [np.mean((Y[v][:, k][m] - (w * A[v][:, k][m] + (1 - w) * B_[v][:, k][m])) ** 2) for w in np.linspace(0, 1, 21)]
            Wb[v][k] = np.linspace(0, 1, 21)[int(np.argmin(errs))]
    return Wb


@torch.no_grad()
def farm_inflow(pt):
    """Per-turbine (B,K,N) -> farm free-stream inflow (B,K): u (inverted through the wake engine), wd, ti, tp, valid."""
    B, K, _ = pt["ws"].shape
    f = lambda x: x.reshape(B * K, N)
    ws, sn, cs, ti, tp = f(pt["ws"]), f(pt["sin"]), f(pt["cos"]), f(pt["ti"]), f(pt["tp"])
    with np.errstate(all="ignore"):
        wd = (np.degrees(np.arctan2(np.nanmean(sn, 1), np.nanmean(cs, 1))) % 360).astype(np.float32)
        ti_a = np.clip(np.nan_to_num(np.nanmedian(ti, 1), nan=0.08), 0.03, 0.35).astype(np.float32)
        tp_a = np.nan_to_num(np.nanmean(tp, 1), nan=10.0).astype(np.float32)
    nok = np.isfinite(ws).sum(1)
    valid = (nok >= max(2, N // 2)) & np.isfinite(wd)
    u = np.full(B * K, np.nan, np.float32)
    idx = np.flatnonzero(valid)
    for i in range(0, len(idx), 8192):
        j = idx[i:i + 8192]
        u[j] = eng.invert_inflow(T(ws[j]), T(wd[j]), T(ti_a[j])).cpu().numpy()
    valid &= np.isfinite(u) & (u >= 3.0) & (u <= 25.0)
    r = lambda x: x.reshape(B, K)
    return dict(u=r(u), wd=r(np.nan_to_num(wd)), ti=r(ti_a), tp=r(tp_a), valid=r(valid))


def circ(x):
    return (x + 180) % 360 - 180


# ------------------------------------------------------------------ setup: blend weights + per-source error spread (val)
Wb = fit_blend(D["val"])
print("blend weights (Chronos share) per step:", {k: np.round(v, 2).tolist() for k, v in Wb.items()}, flush=True)
truth = {sp: farm_inflow(per_turbine(D[sp], "oracle")) for sp in D}
srcs = a.sources.split(",")
INF, SIG = {}, {}
for src in srcs:
    INF[src] = {sp: farm_inflow(per_turbine(D[sp], src, Wb)) for sp in D}
    v, t = INF[src]["val"], truth["val"]
    m = v["valid"] & t["valid"]
    if src == "oracle" or a.no_quad:
        SIG[src] = (np.zeros(v["u"].shape[1]), np.zeros(v["u"].shape[1]))
    else:
        SIG[src] = (np.array([np.std((v["u"][:, k] - t["u"][:, k])[m[:, k]]) for k in range(m.shape[1])]),
                    np.array([np.sqrt(np.mean(circ(v["wd"][:, k] - t["wd"][:, k])[m[:, k]] ** 2)) for k in range(m.shape[1])]))
    te, tt = INF[src]["test"], truth["test"]
    mt = te["valid"] & tt["valid"]
    print(f"  {src:12s} val sigma_u {np.round(SIG[src][0], 2)} sigma_wd {np.round(SIG[src][1], 1)} | test inflow MAE u "
          f"{np.mean(np.abs(te['u'] - tt['u'])[mt]):.3f} m/s, wd {np.mean(np.abs(circ(te['wd'] - tt['wd']))[mt]):.2f} deg", flush=True)

gx, gw = np.polynomial.hermite.hermgauss(3); zu, wu = gx * np.sqrt(2), gw / np.sqrt(np.pi)
gx5, gw5 = np.polynomial.hermite.hermgauss(5); zd, wdq = gx5 * np.sqrt(2), gw5 / np.sqrt(np.pi)
ZU = T(np.repeat(zu, 5)); ZD = T(np.tile(zd, 3)); WQ = T(np.outer(wu, wdq).ravel())
Q = len(WQ)


def run_controller(src, d, inf):
    nW, L = d["G"].shape
    K = DL
    yaw_all = np.zeros((nW, L, N), np.float32)
    prev = torch.zeros(nW, N, device=dev)
    su, swd = T(SIG[src][0][:K]), T(SIG[src][1][:K])
    cal = d["cal"].reshape(nW, L, -1, 4); e5 = np.nan_to_num(d["e5"]).reshape(nW, L, -1, 6)
    U, WD, TI, TP, V = [inf[k].reshape(nW, L, -1) for k in ("u", "wd", "ti", "tp", "valid")]
    U = np.where(V, U, 8.0); WD = np.where(V, WD, 270.0)  # invalid rows are masked out (ok=0) but must stay finite
    for j in range(0, L, K):
        ok = T(V[:, j, :K].all(1).astype(np.float32))  # (nW,)
        u, wd, ti, tp = T(U[:, j, :K]), T(WD[:, j, :K]), T(TI[:, j, :K]), T(TP[:, j, :K])
        # quadrature expansion -> (nW, K, Q)
        uq = torch.clamp(u[:, :, None] + ZU[None, None] * su[None, :, None], 3.0, 25.0)
        wq = (wd[:, :, None] + ZD[None, None] * swd[None, :, None]) % 360
        ex = lambda x: x[:, :, None].expand(nW, K, Q).reshape(-1)
        cal_q = T(cal[:, j, :K])[:, :, None, :].expand(nW, K, Q, 4).reshape(-1, 4)
        e5_q = T(e5[:, j, 0])[:, None, None, :].expand(nW, K, Q, 6).reshape(-1, 6)
        z = torch.atanh(torch.clamp(prev / a.max_yaw, -0.999, 0.999)).clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=0.15)
        for it in range(a.iters):
            g = a.max_yaw * torch.tanh(z)
            gq = g[:, None, None, :].expand(nW, K, Q, N).reshape(-1, N)
            p = eng.power(uq.reshape(-1), wq.reshape(-1), ex(ti), ex(tp), cal_q, e5_q, gq).sum(1).reshape(nW, K, Q)
            pexp = (p * WQ[None, None, :]).sum(2).mean(1)
            obj = pexp - a.lam_yaw * (g ** 2).sum(1) - a.lam_move * ((g - prev) ** 2).sum(1)
            loss = -(obj * ok).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            g = a.max_yaw * torch.tanh(z) * ok[:, None]   # no valid information -> neutral (zero offset)
        prev = g.detach()
        yaw_all[:, j:j + K] = prev.cpu().numpy()[:, None, :]
    return yaw_all.reshape(nW * L, N)


@torch.no_grad()
def realised(d, yaw, tr, engine):
    """Simulated farm power on the realised inflow of the next step (k=1) for each 10-min step, yaw vs zero."""
    B = len(yaw)
    out0, out1 = np.full(B, np.nan, np.float32), np.full(B, np.nan, np.float32)
    v = tr["valid"][:, 0]
    idx = np.flatnonzero(v)
    e5 = np.nan_to_num(d["e5"][:, 0])
    for i in range(0, len(idx), 8192):
        j = idx[i:i + 8192]
        args = (T(tr["u"][j, 0]), T(tr["wd"][j, 0]), T(tr["ti"][j, 0]), T(tr["tp"][j, 0]), T(d["cal"][j, 0]), T(e5[j]))
        out0[j] = engine.power(*args, torch.zeros(len(j), N, device=dev)).sum(1).cpu().numpy()
        out1[j] = engine.power(*args, T(yaw[j])).sum(1).cpu().numpy()
    return out0, out1


rows, per_step = [], {}
d, tr = D["test"], truth["test"]
for src in srcs:
    t0 = time.time()
    yaw = run_controller(src, d, INF[src]["test"])
    for en, engine in engines.items():
        p0, p1 = realised(d, yaw, tr, engine)
        m = np.isfinite(p0)
        nW, L = d["G"].shape
        y3 = yaw.reshape(nW, L, N)
        travel = np.abs(np.diff(y3, axis=1)).sum(2).mean() * 6  # deg per hour, summed over turbines
        rows.append(dict(farm=farm, delta=DL, source=src, engine=en, n=int(m.sum()),
                         gain_pct=100 * (p1[m].sum() / p0[m].sum() - 1), gain_kW=float(np.mean(p1[m] - p0[m])),
                         share_steps_losing=float(np.mean(p1[m] < p0[m] - 1.0)),
                         mean_abs_yaw=float(np.abs(yaw[m]).mean()), travel_deg_per_h_farm=float(travel)))
        if en == "nominal":
            per_step[src] = (p0, p1)
    print(f"  {src}: {time.time()-t0:.0f}s  " + " | ".join(f"{r['engine']} {r['gain_pct']:+.2f}%" for r in rows if r["source"] == src), flush=True)

res = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(f"\n=== {farm} Model 3 test (2022+, {d['G'].shape[0]} random 24 h windows), decision every {10*DL} min ===")
print(res.pivot_table(index="source", columns="engine", values="gain_pct").round(3).to_string())
print(res[res.engine == "nominal"][["source", "n", "gain_pct", "gain_kW", "share_steps_losing", "mean_abs_yaw", "travel_deg_per_h_farm"]].round(3).to_string(index=False))
# by realised wind direction sector (nominal engine)
sec = (tr["wd"][:, 0] // 30 * 30).astype(int)
tab = {src: pd.Series(per_step[src][1] - per_step[src][0]).groupby(sec).mean() for src in per_step}
print("\nmean gain kW by realised wd sector (nominal):")
print(pd.DataFrame(tab).round(1).to_string())
os.makedirs(os.path.join(W, "results"), exist_ok=True)
tag = a.tag or f"d{DL}_{a.yaw_power}"
res.to_csv(os.path.join(W, "results", f"m3_{farm}_{tag}.csv"), index=False)
json.dump({"blend_w": {k: v.tolist() for k, v in Wb.items()}, "sigma": {k: [v[0].tolist(), v[1].tolist()] for k, v in SIG.items()},
           "args": vars(a)}, open(os.path.join(W, "results", f"m3_{farm}_{tag}.json"), "w"))
