"""Frozen M1 v3 (power) and M2 v5-OPT (input forecaster) from lospollos.ipynb, verbatim architectures."""
import math, os
import numpy as np
import torch, torch.nn as nn

from .farm import W, HORIZONS, N_H, RATED

HORIZON_HRS = [s / 6.0 for s in [1, 3, 6, 12, 18, 36]]


# ----------------------------------------------------------------------------- M1 v3
class M1ResBlock(nn.Module):
    def __init__(self, dim, drop=0.05):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim); self.ln1 = nn.LayerNorm(dim); self.act = nn.SiLU()
        self.drop = nn.Dropout(drop); self.fc2 = nn.Linear(dim, dim); self.ln2 = nn.LayerNorm(dim)
    def forward(self, x): return self.act(x + self.ln2(self.fc2(self.drop(self.act(self.ln1(self.fc1(x)))))))


class AerodynamicPriorWithYaw(nn.Module):
    def __init__(self, rated_power=2050.0, u_mid_init=8.5):
        super().__init__()
        self.rated = rated_power
        self.u_mid = nn.Parameter(torch.tensor(float(u_mid_init))); self.u_scale = nn.Parameter(torch.tensor(1.8))
        self.cut_in = nn.Parameter(torch.tensor(3.0)); self.p_raw = nn.Parameter(torch.tensor(0.0))
    def forward(self, u_iec, vane_deg):
        s = torch.sigmoid((u_iec - self.u_mid) / torch.clamp(self.u_scale, min=0.5))
        return self.rated * s * torch.sigmoid((u_iec - self.cut_in) * 3.0) * (torch.clamp(torch.cos(torch.deg2rad(vane_deg)), min=0.5) ** (1.8 + torch.sigmoid(self.p_raw)))


class Model1PINNv3(nn.Module):
    def __init__(self, num_inputs=19, num_turbines=14, emb_dim=12, hidden_dim=128,
                 num_res_blocks=4, res_drop=0.06, sig_drop=0.14, rated_power=2050.0):
        super().__init__()
        self.rated = rated_power
        self.register_buffer("ws_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ws_scale", torch.tensor(1.0, dtype=torch.float32))
        self.prior = AerodynamicPriorWithYaw(rated_power)
        self.turb_embed = nn.Embedding(num_turbines, emb_dim)
        self.in_proj = nn.Sequential(nn.Linear(num_inputs + emb_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.res_blocks = nn.ModuleList([M1ResBlock(hidden_dim, drop=res_drop) for _ in range(num_res_blocks)])
        self.out_proj = nn.Sequential(nn.Linear(hidden_dim, 64), nn.LayerNorm(64), nn.SiLU())
        self.head_mu = nn.Linear(64, 1)
        self.sig_net = nn.Sequential(
            nn.Linear(num_inputs + emb_dim + 2, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(sig_drop),
            nn.Linear(96, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(sig_drop),
            nn.Linear(96, 1))
    def forward(self, x_cont, turb_idx, density_factor, vane_deg):
        ws_raw = x_cont[:, 0] * self.ws_scale + self.ws_mean
        u_iec = ws_raw * density_factor
        p_base = self.prior(u_iec.unsqueeze(-1), vane_deg.unsqueeze(-1))
        x_in = torch.cat([x_cont, self.turb_embed(turb_idx)], dim=-1)
        h = self.in_proj(x_in)
        for b in self.res_blocks: h = b(h)
        mu = torch.clamp(p_base + self.head_mu(self.out_proj(h)), min=0.0, max=self.rated * 1.05)
        sig_in = torch.cat([x_in, p_base / self.rated, (u_iec / 20.0).unsqueeze(-1)], dim=-1)
        sig = torch.clamp(torch.exp(0.5 * self.sig_net(sig_in)), min=3.0, max=150.0)
        return p_base.squeeze(-1), mu.squeeze(-1), sig.squeeze(-1)


class M1Wrapper:
    """M1 v3 frozen power model + the exact input assembly used in the M2 v5 evaluation."""
    def __init__(self, farm, device):
        fp = os.path.join(W, "models", f"pinn_model1_v3_{farm}_reg.pt")
        if not os.path.exists(fp):
            fp = os.path.join(W, "models", f"pinn_model1_v3_{farm}.pt")
        c1 = torch.load(fp, map_location=device, weights_only=False)
        bp = c1["best_params"]
        self.m = Model1PINNv3(len(c1["input_cols"]), len(c1["turb_to_idx"]), int(bp["emb_dim"]), int(bp["hidden_dim"]),
                              int(bp["num_res_blocks"]), res_drop=bp.get("res_drop", 0.0), sig_drop=bp.get("sig_drop", 0.05),
                              rated_power=RATED).to(device)
        self.m.load_state_dict(c1["model_state_dict"]); self.m.eval()
        for p in self.m.parameters(): p.requires_grad_(False)
        self.mean = torch.tensor(c1["scaler_mean"].astype(np.float32), device=device)
        self.scale = torch.tensor(c1["scaler_scale"].astype(np.float32), device=device)
        # kelmarsh eval applied the val-calibrated sigma factor, penmanshiel did not (kept raw) -> replicate
        self.alpha = float(c1.get("sig_alpha_val", 1.0)) if farm == "kelmarsh" else 1.0
        self.turb_to_idx = {int(k): v for k, v in c1["turb_to_idx"].items()}
        self.device = device

    @torch.no_grad()
    def power(self, ws, sin, cos, tp, ti, hs, hc, anc, tidx1, e5):
        """All inputs 1-D tensors of length B except anc (B,14) and e5 (B,6). Returns (mu, sig) kW."""
        z = torch.zeros_like(ws)
        raw = torch.stack([ws, sin, cos, z, z, tp, ti, anc[:, 11], anc[:, 12], anc[:, 13], anc[:, 9], anc[:, 10], hs, hc,
                           e5[:, 0], e5[:, 1], e5[:, 2], e5[:, 3], e5[:, 4]], dim=-1)
        x = (raw - self.mean) / self.scale
        dfac = (e5[:, 5] / 1.225) ** (1.0 / 3.0)
        _, mu, sig = self.m(x, tidx1, dfac, torch.zeros_like(ws))
        return mu, torch.clamp(sig * self.alpha, 3.0, 150.0)


# ----------------------------------------------------------------------------- M2 v5-OPT
class CausalTCNBlock(nn.Module):
    def __init__(self, ch, dilation, dropout=0.20):
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(ch, ch, kernel_size=3, dilation=dilation, padding=self.pad)
        self.gn = nn.GroupNorm(8, ch); self.act = nn.SiLU(); self.drop = nn.Dropout(dropout)
    def forward(self, x): return self.act(x + self.drop(self.gn(self.conv(x)[:, :, :-self.pad])))


class RegResBlock(nn.Module):
    def __init__(self, dim, dropout=0.25):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim); self.ln1 = nn.LayerNorm(dim); self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout); self.fc2 = nn.Linear(dim, dim); self.ln2 = nn.LayerNorm(dim)
    def forward(self, x): return self.act(x + self.ln2(self.fc2(self.drop(self.act(self.ln1(self.fc1(x)))))))


class ForecasterV5TCN(nn.Module):
    def __init__(self, use_real_nwp=False, seq_ch=7, era5_c_dim=18, era5_nwp_dim=7, num_feats=33,
                 num_turbines=14, emb_dim=4, hidden_dim=96, dropout=0.275):
        super().__init__()
        self.use_real_nwp = use_real_nwp
        self.turb_embed = nn.Embedding(num_turbines, emb_dim)
        dphi = torch.tensor([2.0 * math.pi * h / 24.0 for h in HORIZON_HRS], dtype=torch.float32).unsqueeze(0)
        self.register_buffer("cos_dphi", torch.cos(dphi)); self.register_buffer("sin_dphi", torch.sin(dphi))
        self.tcn_in = nn.Sequential(nn.Conv1d(seq_ch, 48, kernel_size=1), nn.SiLU())
        self.tcn_blocks = nn.Sequential(CausalTCNBlock(48, 1, dropout*0.5), CausalTCNBlock(48, 2, dropout*0.5), CausalTCNBlock(48, 4, dropout*0.5))
        self.tcn_proj = nn.Sequential(nn.Linear(96, 48), nn.LayerNorm(48), nn.SiLU())
        in_dim = num_feats + era5_c_dim + 48 + emb_dim
        self.wide_dws = nn.Linear(num_feats + era5_c_dim, N_H); self.wide_dti = nn.Linear(num_feats + era5_c_dim, N_H)
        self.wide_dtp = nn.Linear(num_feats + era5_c_dim, N_H); self.wide_dsin = nn.Linear(num_feats + era5_c_dim, N_H); self.wide_dcos = nn.Linear(num_feats + era5_c_dim, N_H)
        self.diurnal_ws = nn.Linear(8, 1, bias=False); self.diurnal_ti = nn.Linear(8, 1, bias=False); self.diurnal_tp = nn.Linear(8, 1, bias=False)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout))
        self.res_blocks = nn.ModuleList([RegResBlock(hidden_dim, dropout), RegResBlock(hidden_dim, dropout)])
        self.out_proj = nn.Sequential(nn.Linear(hidden_dim, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(dropout))
        nwp_extra = (era5_nwp_dim + 4) if use_real_nwp else 0
        self.horizon_emb = nn.Parameter(torch.randn(1, N_H, 8) * 0.05)
        self.h_dec = nn.Sequential(nn.Linear(64 + 8 + 8 + nwp_extra, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(dropout))
        self.dec_dws = nn.Linear(64, 1); self.dec_dsin = nn.Linear(64, 1); self.dec_dcos = nn.Linear(64, 1)
        self.dec_dti = nn.Linear(64, 1); self.dec_dtp = nn.Linear(64, 1)
        if use_real_nwp:
            self.nwp_ws_h = nn.Parameter(torch.zeros(N_H, era5_nwp_dim + 4))
            self.nwp_tp_h = nn.Parameter(torch.zeros(N_H, era5_nwp_dim + 4))
        sig_in_dim = num_feats + era5_c_dim + 48 + (N_H * 2 if use_real_nwp else 0)
        self.sig_net = nn.Sequential(nn.Linear(sig_in_dim, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(dropout * 0.6), nn.Linear(64, 64), nn.LayerNorm(64), nn.SiLU())
        self.h_lvs_ws = nn.Linear(64, N_H); self.h_lvs_wd = nn.Linear(64, N_H); self.h_lvs_ti = nn.Linear(64, N_H); self.h_lvs_tp = nn.Linear(64, N_H)
        init_acf = torch.tensor([0.96, 0.92, 0.89, 0.84, 0.79, 0.67])
        self.alpha_ws_raw = nn.Parameter(torch.log(init_acf / (1.0 - init_acf)))
        self.alpha_ti_raw = nn.Parameter(torch.tensor([1.0, 0.2, -0.3, -0.7, -1.0, -1.5]))

    def forward(self, x_tab, x_era_c, x_seq, anc, tidx, x_nwp=None, nwp_raw_fut=None):
        ws0, ws6h, sin0, cos0, ti0, ti1h, tp0, hsin0, hcos0, msin, mcos = [anc[:, i:i+1] for i in range(11)]
        s_feat = self.tcn_blocks(self.tcn_in(x_seq.transpose(1, 2)))
        h_seq = self.tcn_proj(torch.cat([s_feat[:, :, -1], s_feat[:, :, -6:].mean(dim=-1)], dim=-1))
        x_wide = torch.cat([x_tab, x_era_c], dim=-1)
        h_sin_fut = hsin0 * self.cos_dphi + hcos0 * self.sin_dphi
        h_cos_fut = hcos0 * self.cos_dphi - hsin0 * self.sin_dphi
        fut_t = torch.stack([h_sin_fut, h_cos_fut, h_sin_fut - hsin0, h_cos_fut - hcos0,
                             msin * h_sin_fut, msin * h_cos_fut, mcos * h_sin_fut, mcos * h_cos_fut], dim=-1)
        feat = self.in_proj(torch.cat([x_wide, h_seq, self.turb_embed(tidx)], dim=-1))
        for b in self.res_blocks: feat = b(feat)
        dec_parts = [self.out_proj(feat).unsqueeze(1).expand(-1, N_H, -1), self.horizon_emb.expand(x_tab.shape[0], -1, -1), fut_t]
        nwp_w, nwp_t = 0.0, 0.0
        sig_parts = [x_wide, h_seq]
        if self.use_real_nwp and x_nwp is not None and nwp_raw_fut is not None:
            d_ws = (nwp_raw_fut[:, :, 0] - ws0) / 5.0
            d_sn, d_cs = nwp_raw_fut[:, :, 1] - sin0, nwp_raw_fut[:, :, 2] - cos0
            d_tp = (nwp_raw_fut[:, :, 3] - tp0) / 5.0
            nwp_comb = torch.cat([x_nwp, torch.stack([d_ws, d_sn, d_cs, d_tp], dim=-1)], dim=-1)
            dec_parts.append(nwp_comb)
            nwp_w = torch.einsum("bhd,hd->bh", nwp_comb, self.nwp_ws_h)
            nwp_t = torch.einsum("bhd,hd->bh", nwp_comb, self.nwp_tp_h)
            sig_parts.extend([d_ws, torch.hypot(d_sn, d_cs)])
        hd = self.h_dec(torch.cat(dec_parts, dim=-1))
        hs = self.sig_net(torch.cat(sig_parts, dim=-1))
        a_ws = torch.sigmoid(self.alpha_ws_raw).unsqueeze(0)
        mu_ws = torch.clamp(a_ws * ws0 + (1.0 - a_ws) * ws6h + self.wide_dws(x_wide) + self.diurnal_ws(fut_t).squeeze(-1) + self.dec_dws(hd).squeeze(-1) + nwp_w, 0.0, 35.0)
        sig_ws = torch.clamp(torch.exp(0.5 * self.h_lvs_ws(hs)), 0.05, 10.0)
        s_raw, c_raw = sin0 + self.wide_dsin(x_wide) + self.dec_dsin(hd).squeeze(-1), cos0 + self.wide_dcos(x_wide) + self.dec_dcos(hd).squeeze(-1)
        norm = torch.sqrt(s_raw ** 2 + c_raw ** 2 + 1e-8)
        sig_wd = torch.clamp(torch.exp(0.5 * self.h_lvs_wd(hs)), 0.02, 2.5)
        a_ti = torch.sigmoid(self.alpha_ti_raw).unsqueeze(0)
        mu_ti = torch.clamp(a_ti * ti0 + (1.0 - a_ti) * ti1h + self.wide_dti(x_wide) + self.diurnal_ti(fut_t).squeeze(-1) + self.dec_dti(hd).squeeze(-1), 0.0, 1.0)
        sig_ti = torch.clamp(torch.exp(0.5 * self.h_lvs_ti(hs)), 0.005, 0.5)
        mu_tp = tp0 + self.wide_dtp(x_wide) + self.diurnal_tp(fut_t).squeeze(-1) + self.dec_dtp(hd).squeeze(-1) + nwp_t
        sig_tp = torch.clamp(torch.exp(0.5 * self.h_lvs_tp(hs)), 0.05, 15.0)
        return (mu_ws, sig_ws), (s_raw / norm, c_raw / norm, sig_wd), (mu_ti, sig_ti), (mu_tp, sig_tp), (h_sin_fut, h_cos_fut)


def load_m2(farm, device, tag="causal"):
    ck = torch.load(os.path.join(W, "models", f"pinn_m2_v5_opt_{tag}_{farm}.pt"), map_location=device, weights_only=False)
    cfg = ck["win_cfg"]
    m = ForecasterV5TCN(use_real_nwp=ck["use_real_nwp"], num_turbines=len(ck["turb_to_idx"]),
                        hidden_dim=cfg["hidden"], dropout=cfg["drop"]).to(device)
    m.load_state_dict(ck["model_state_dict"]); m.eval()
    return m, ck
