"""
Farm simulator used by Model 3: wake model (team's super-Gaussian + yaw deflection, parameters calibrated on
SMARTEOLE, `model3_controller_summary.pt`) feeding frozen M1 v3 per turbine.

Port of `eval_farm_power` from lospollos.ipynb cells 45/48, generalised to both farms, plus
  * `invert_inflow`: free-stream inflow from per-turbine (waked) nacelle values, measured or forecast.
    The team fed the farm-mean nacelle ws (already wake-reduced) as free stream, which double-counts wakes.
  * `scale` knobs (deflection / wake expansion / wake depth) for model-mismatch robustness tests.
"""
import os, math
import numpy as np, pandas as pd, torch

from .farm import W, RATED
from .models import M1Wrapper

VDAMP, V_SAT = 0.6964, 17.9   # commanded yaw offset -> effective vane seen by M1 (team calibration on SMARTEOLE)
DEFL_SIGN = -1.0


def _layout(farm):
    import sys
    sys.path.insert(0, os.path.join(W, "code"))
    import common
    common.W = W
    s, D = common.layout(farm)
    return s.sort_index(), D


class FarmEngine:
    def __init__(self, farm, s, device, wake_params=None, defl_scale=1.0, kw_scale=1.0, amp_scale=1.0, use_farm_calib=True):
        self.farm, self.dev = farm, device
        lay, self.D = _layout(farm)
        self.turbines = list(s["turbines"])
        lay = lay.loc[self.turbines]
        self.N = len(self.turbines)
        # use the exact x/y/elev values M1 was trained with (from the M2/M1 tables)
        xyz = s["m2"].groupby("tidx")[["x", "y", "elev"]].first().sort_index().values.astype(np.float32)
        T = lambda a: torch.tensor(np.asarray(a, np.float32), device=device)
        self.x, self.y, self.e = T(xyz[:, 0]), T(xyz[:, 1]), T(xyz[:, 2])
        hub = lay["Hub Height (m)"].values if "Hub Height (m)" in lay.columns else np.full(self.N, 59.0)
        self.z = self.e + T(hub)
        self.m1w = M1Wrapper(farm, device)
        self.m1 = self.m1w.m
        self.tidx1 = torch.tensor([self.m1w.turb_to_idx[t] for t in self.turbines], device=device)
        wp = wake_params or torch.load(os.path.join(W, "models", "model3_controller_summary.pt"),
                                       map_location="cpu", weights_only=False)["wake_params"]
        self.KA, self.KB = wp["ka"] * kw_scale, wp["kb"] * kw_scale
        self.EPS0, self.C_DEFL, self.P_YAW = wp["eps0"], wp["c_defl"] * defl_scale, wp["p_yaw"]
        self.amp_scale = amp_scale
        self.wd_bias = 0.0
        self.yaw_power = "m1"   # "m1": M1's learned vane response (team) | "cos": steering-only (see power())
        cal = os.path.join(W, "models", f"m3_wake_calib_{farm}.pt")
        if use_farm_calib and os.path.exists(cal):
            c = torch.load(cal, map_location="cpu", weights_only=False)
            self.KA, self.KB, self.EPS0 = c["ka"] * kw_scale, c["kb"] * kw_scale, c["eps0"]
            self.amp_scale, self.wd_bias = c["amp"] * amp_scale, c["wd_bias"]
        self.eye = (1.0 - torch.eye(self.N, device=device)).unsqueeze(0)
        self.dx = self.x.unsqueeze(1) - self.x.unsqueeze(0)
        self.dy = self.y.unsqueeze(1) - self.y.unsqueeze(0)
        self.dz = self.z.unsqueeze(1) - self.z.unsqueeze(0)
        self._ct_grid()

    # -- thrust curve derived from M1 (team method: Cp from M1 power curve -> induction -> Ct) --
    @torch.no_grad()
    def _ct_grid(self):
        N, dev = self.N, self.dev
        A = math.pi * (self.D / 2.0) ** 2
        vals = []
        for v in np.linspace(2.5, 25.0, 226, dtype=np.float32):
            raw = torch.zeros((N, 19), device=dev)
            raw[:, 0], raw[:, 2], raw[:, 5], raw[:, 6] = float(v), 1.0, 10.0, 0.08
            raw[:, 7], raw[:, 8], raw[:, 9] = self.x, self.y, self.e
            raw[:, 11], raw[:, 13], raw[:, 14], raw[:, 15], raw[:, 16] = 1.0, 1.0, 1000.0, 80.0, float(v) * 1.25
            _, p, _ = self.m1((raw - self.m1w.mean) / self.m1w.scale, self.tidx1, torch.ones(N, device=dev), torch.zeros(N, device=dev))
            cp = min(0.57, max(0.01, (float(p.mean()) * 1000.0 / (0.5 * 1.225 * A * float(v) ** 3)) / 0.85))
            lo, hi = 0.0, 0.3333
            for _ in range(25):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if 4 * mid * (1 - mid) ** 2 < cp else (lo, mid)
            a = 0.5 * (lo + hi)
            vals.append(float(np.clip(4 * a * (1 - a), 0.06, 0.84)))
        self.ct = torch.tensor(vals, device=dev)

    def _interp_ct(self, ws):
        f = torch.clamp((torch.nan_to_num(ws, nan=8.0) - 2.5) * 10.0, 0.0, 224.999)
        i0 = f.long(); fr = f - i0.float()
        return self.ct[i0] * (1 - fr) + self.ct[i0 + 1] * fr

    def geometry(self, wd_deg):
        wr = torch.deg2rad(wd_deg)
        wx, wy = -torch.sin(wr), -torch.cos(wr)
        x_down = wx[:, None, None] * self.dx + wy[:, None, None] * self.dy   # >0: i downstream of j
        y_lat = -wy[:, None, None] * self.dx + wx[:, None, None] * self.dy
        return x_down, y_lat

    def local(self, ws_inf, wd_deg, ti_inf, yaw_cmd):
        """Local (waked) wind speed and TI at every turbine. ws_inf, wd, ti: (B,), yaw_cmd (B,N) deg."""
        B, N, D = ws_inf.shape[0], self.N, self.D
        vane = V_SAT * torch.tanh(VDAMP * yaw_cmd / V_SAT)
        g = torch.deg2rad(vane)
        x_down, y_lat = self.geometry(wd_deg + self.wd_bias)
        mask = (x_down > 0.25 * D).float() * self.eye
        xd = torch.clamp(x_down / D, min=0.25)
        u = ws_inf.unsqueeze(1).expand(B, N)
        ti = ti_inf.unsqueeze(1).expand(B, N)
        for _ in range(2):
            ct = self._interp_ct(u) * (torch.cos(g) ** self.P_YAW)
            ctm, tim, gm = ct.unsqueeze(1).expand(B, N, N), ti.unsqueeze(1).expand(B, N, N), g.unsqueeze(1).expand(B, N, N)
            kw = self.KA * tim + self.KB
            sw = kw * xd + self.EPS0 * torch.sqrt(0.5 * (1 + torch.sqrt(torch.clamp(1 - ctm, min=0.05))))
            nsg = 3.11 * torch.exp(-0.68 * xd) + 2.0
            # DEFL_SIGN=-1: +yaw_cmd follows the SMARTEOLE logged-offset convention. With the team's original sign the
            # engine predicts a -2.8% loss for the offsets actually applied in the campaign (measured: +1.3%).
            defl = DEFL_SIGN * self.C_DEFL * 0.5 * ctm * torch.sin(gm) * torch.cos(gm) ** 2 * xd / torch.clamp(1 + 2 * kw * xd, min=1.0)
            r = torch.sqrt((y_lat / D - defl) ** 2 + (self.dz / D) ** 2 + 1e-6)
            rad = torch.exp(-(r ** nsg) / (2 * sw ** 2 + 1e-6))
            amp = self.amp_scale * (1 - torch.sqrt(torch.clamp(1 - ctm / (8 * sw ** 2 + 1e-4), min=0.02)))
            dij = mask * amp * rad
            u = ws_inf.unsqueeze(1) * torch.clamp(1 - torch.sqrt((dij ** 2).sum(2) + 1e-8), min=0.15, max=1.0)
            tadd = mask * 0.73 * torch.clamp(0.5 * (1 - torch.sqrt(torch.clamp(1 - ctm, min=0.05))), min=0) ** 0.8325 * tim ** -0.0325 * xd ** -0.32
            ti = torch.clamp(torch.sqrt(ti_inf.unsqueeze(1) ** 2 + (tadd ** 2).sum(2) + 1e-8), 0.01, 0.8)
        return u, ti, vane

    def power(self, ws_inf, wd_deg, ti_inf, tp, cal, e5, yaw_cmd):
        """Per-turbine M1 power (B,N) kW. cal (B,4) = msin, mcos, hsin, hcos ; e5 (B,6) = sp, rh, gust, shear, veer, rho."""
        B, N = ws_inf.shape[0], self.N
        u, ti, vane = self.local(ws_inf, wd_deg, ti_inf, yaw_cmd)
        wr = torch.deg2rad(wd_deg)
        ex = lambda v: v.unsqueeze(1).expand(B, N)
        raw = torch.stack([u, ex(torch.sin(wr)), ex(torch.cos(wr)), vane, vane.abs(), ex(tp), ti,
                           self.x.expand(B, N), self.y.expand(B, N), self.e.expand(B, N),
                           ex(cal[:, 0]), ex(cal[:, 1]), ex(cal[:, 2]), ex(cal[:, 3]),
                           ex(e5[:, 0]), ex(e5[:, 1]), ex(e5[:, 2]), ex(e5[:, 3]), ex(e5[:, 4])], -1).reshape(B * N, 19)
        dfac = (ex(e5[:, 5]).reshape(-1) / 1.225) ** (1 / 3)
        if self.yaw_power == "cos":
            # steering-only: M1 sees the turbine aligned; yaw costs the physical cos^p loss (p from M1's own prior),
            # so the controller cannot exploit M1's learned (possibly sensor-biased) vane response.
            raw = raw.clone(); raw[:, 3] = 0.0; raw[:, 4] = 0.0
            _, mu, _ = self.m1((raw - self.m1w.mean) / self.m1w.scale, self.tidx1.expand(B, N).reshape(-1), dfac, torch.zeros_like(dfac))
            p = 1.8 + torch.sigmoid(self.m1.prior.p_raw)
            mu = mu * torch.clamp(torch.cos(torch.deg2rad(vane.reshape(-1))), min=0.5) ** p
            return mu.reshape(B, N)
        _, mu, _ = self.m1((raw - self.m1w.mean) / self.m1w.scale, self.tidx1.expand(B, N).reshape(-1), dfac, vane.reshape(-1))
        return mu.reshape(B, N)

    @torch.no_grad()
    def invert_inflow(self, ws_obs, wd_deg, ti_inf, iters=3):
        """Free-stream speed u such that the simulated (unyawed) local speeds match the observed per-turbine
        nacelle speeds on average. ws_obs (B,N) may contain NaN (turbine missing)."""
        ok = torch.isfinite(ws_obs)
        obs_mean = torch.where(ok, ws_obs, torch.zeros_like(ws_obs)).sum(1) / ok.sum(1).clamp(min=1)
        u = obs_mean.clone()
        z = torch.zeros(ws_obs.shape, device=ws_obs.device)
        for _ in range(iters):
            loc, _, _ = self.local(u.clamp(1.0, 35.0), wd_deg, ti_inf, z)
            ratio = torch.where(ok, loc, torch.zeros_like(loc)).sum(1) / ok.sum(1).clamp(min=1) / u.clamp(min=0.5)
            u = obs_mean / ratio.clamp(min=0.3)
        return u
