"""
Farm state for M2-style forecasting experiments on hasta.

Faithful port of the data prep used by the M2 v5-OPT training cells in lospollos.ipynb
(cells 44 = kelmarsh, 47 = penmanshiel), so models evaluated here are scored on exactly
the same test rows / targets / M1-power propagation as the existing M2 v5 checkpoints.

Built state is cached to {W}/cache/{farm}_state.pkl (first build ~1-2 min per farm).
"""
import os, sys, gc, pickle, time
import numpy as np, pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
W = os.environ.get("LPW_W", os.path.join(REPO_ROOT, "kaggle", "working"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

TS = "Date and time"
RATED = 2050.0
HORIZONS = ["10m", "30m", "1h", "2h", "3h", "6h"]
HORIZON_STEPS = [1, 3, 6, 12, 18, 36]
N_H = len(HORIZONS)
MAX_H = max(HORIZON_STEPS)

GRID_START = {"penmanshiel": "2017-01-01", "kelmarsh": "2018-01-01"}

M2_FEATS = [
    "x", "y", "elev", "is_running_0", "h_sin", "h_cos", "m_sin", "m_cos",
    "ws_0", "ws_d1", "ws_d3", "ws_1h", "ws_1h_std", "ws_3h", "ws_6h",
    "ti_0", "ti_1h", "ti_3h", "tp_0", "tp_1h", "tp_3h",
    "sin_0", "cos_0", "sin_1h", "cos_1h", "d_wd_1",
    "f_ws_0", "f_ws_1h", "f_ws_6h", "f_ti_1h", "f_tp_0", "f_sin_0", "f_cos_0",
]
ERA5_CAUSAL_COLS = [
    "era5_t2m", "era5_rh", "era5_msl", "era5_dp_3h", "era5_dp_6h",
    "era5_ws10", "era5_ws100", "era5_gust10", "era5_sin100", "era5_cos100",
    "era5_shear", "era5_veer", "era5_rho",
    "era5_dp_24h", "era5_dt_24h", "ws_24h_mean", "ws_72h_mean", "ws_24h_std",
]
NWP_COLS = ["era5_ws100", "era5_sin100", "era5_cos100", "era5_t2m", "era5_rh", "era5_msl", "era5_gust10"]


def _load_feat(farm):
    sys.path.insert(0, os.path.join(W, "code"))
    import common  # the team's frozen helper (load_feat + flags)
    common.W = W
    return common.load_feat(farm, all_flags=True)


def build_state(farm, use_cache=True):
    cp = os.path.join(W, "cache", f"{farm}_state.pkl")
    if use_cache and os.path.exists(cp):
        with open(cp, "rb") as f:
            return pickle.load(f)
    t0 = time.time()
    start = GRID_START[farm]
    d = _load_feat(farm)
    d = d[d[TS] >= start].copy()
    ws_col, wd_col, t_col = "Wind speed (m/s)", "Wind direction (°)", "Nacelle ambient temperature (°C)"
    d["TI"] = d["Wind speed, Standard deviation (m/s)"] / d[ws_col].where(d[ws_col] >= 1.0)
    bad = d["sensor_drift"].fillna(False) | d["core_nan"].fillna(False)

    if farm == "penmanshiel":
        grid = pd.date_range(start, d[TS].max(), freq="10min")
    else:
        grid = pd.date_range(d[TS].min(), d[TS].max(), freq="10min")
    ts_to_gidx = pd.Series(np.arange(len(grid), dtype=np.int64), index=grid)

    def piv(col):
        return d.assign(_v=d[col].where(~bad)).pivot(index=TS, columns="turbine", values="_v").reindex(grid)

    pv_ws, pv_wd, pv_ti, pv_tp = piv(ws_col), piv(wd_col), piv("TI"), piv(t_col)
    turbines = [int(t) for t in pv_ws.columns]
    # extra raw channels for analysis / possible covariates (not used by M1)
    pv_running = d.assign(_v=(~d["mask_m1"]).astype(float)).pivot(index=TS, columns="turbine", values="_v").reindex(grid)

    f_ws_med = pv_ws.median(axis=1)
    tr_gmask = np.asarray(grid.year <= 2020)

    def z_norm_seq(arr):
        mu = float(np.nanmean(arr[tr_gmask])); sd = float(np.nanstd(arr[tr_gmask]) + 1e-6)
        return np.nan_to_num((arr - mu) / sd, nan=0.0).astype(np.float32)

    wd_r = np.deg2rad(pv_wd.values)
    f_ws_g = np.repeat(f_ws_med.values[:, None], pv_ws.shape[1], axis=1)
    grid_seq = np.stack([
        z_norm_seq(pv_ws.values), np.nan_to_num(np.sin(wd_r), nan=0.0).astype(np.float32),
        np.nan_to_num(np.cos(wd_r), nan=0.0).astype(np.float32), z_norm_seq(pv_ti.values),
        z_norm_seq(pv_tp.values), z_norm_seq(f_ws_g), np.isfinite(pv_ws.values).astype(np.float32),
    ], axis=-1)  # (T, N, 7)

    m1_df = pd.read_parquet(os.path.join(W, "parquet/train", f"{farm}_m1_clean.parquet"), columns=[TS, "turbine", "ws", "power_kw"])
    m1_df = m1_df[m1_df["ws"].between(3.0, 20.0)]
    pv_pow = m1_df.pivot(index=TS, columns="turbine", values="power_kw").reindex(index=grid, columns=pv_ws.columns).values.astype(np.float32)

    era5 = pd.read_parquet(os.path.join(W, "parquet/era5", f"{farm}_era5_10min.parquet")).set_index(TS).reindex(grid)
    f_ws_s = f_ws_med.ffill().bfill()
    era5["era5_dp_24h"] = (era5["era5_msl"] - era5["era5_msl"].shift(144)).fillna(0.0)
    era5["era5_dt_24h"] = (era5["era5_t2m"] - era5["era5_t2m"].shift(144)).fillna(0.0)
    era5["ws_24h_mean"] = f_ws_s.rolling(144, min_periods=1).mean().values
    era5["ws_72h_mean"] = f_ws_s.rolling(432, min_periods=1).mean().values
    era5["ws_24h_std"] = f_ws_s.rolling(144, min_periods=6).std().fillna(1.5).values
    era5_c_raw = era5[ERA5_CAUSAL_COLS].values.astype(np.float32)
    era5_m1_raw = era5[["era5_sp", "era5_rh", "era5_gust10", "era5_shear", "era5_veer", "era5_rho"]].values.astype(np.float32)

    nwp_fp = os.path.join(W, "parquet/era5", f"{farm}_nwp_hist_full_10min.parquet")
    if not os.path.exists(nwp_fp):
        nwp_fp = os.path.join(W, "parquet/era5", f"{farm}_nwp_hist_10min.parquet")
    nwp = pd.read_parquet(nwp_fp).set_index(TS).reindex(grid)
    nwp_raw = nwp[NWP_COLS].values.astype(np.float32)  # NaN where NWP missing (kept NaN on purpose)

    m2 = pd.read_parquet(os.path.join(W, "parquet/train", f"{farm}_m2_clean.parquet"))
    m2 = m2[m2[TS] >= start].copy()
    m2["gidx"] = m2[TS].map(ts_to_gidx).astype(np.int64)
    m2 = m2[m2["gidx"].between(35, len(grid) - 37)].reset_index(drop=True)
    tmap = {t: i for i, t in enumerate(turbines)}
    assert sorted(m2["turbine"].unique().tolist()) == turbines, "turbine set mismatch between m2 table and grid"
    m2["tidx"] = m2["turbine"].map(tmap).astype(np.int64)
    keep = ["gidx", "tidx", "turbine", "year", "is_test"] + M2_FEATS + ["wd_0"] + \
           [f"y_{v}_{h}" for h in HORIZONS for v in ("ws", "wd", "ti", "tp")]
    m2 = m2[keep]

    s = dict(
        farm=farm, grid=grid, turbines=turbines,
        ws=pv_ws.values.astype(np.float32), wd=pv_wd.values.astype(np.float32),
        ti=pv_ti.values.astype(np.float32), tp=pv_tp.values.astype(np.float32),
        running=pv_running.values.astype(np.float32),
        grid_seq=grid_seq, pv_pow=pv_pow, era5_c_raw=era5_c_raw, era5_m1_raw=era5_m1_raw,
        nwp_raw=nwp_raw, m2=m2,
    )
    os.makedirs(os.path.dirname(cp), exist_ok=True)
    with open(cp, "wb") as f:
        pickle.dump(s, f, protocol=pickle.HIGHEST_PROTOCOL)
    del d; gc.collect()
    print(f"[{farm}] state built in {time.time()-t0:.0f}s: T={len(grid):,} N={len(turbines)} m2 rows={len(m2):,}")
    return s


def anc_pack(m2rows):
    """The 14-column anchor pack used by M2 v5 and by the M1 power propagation."""
    return np.stack([m2rows[c].values for c in
                     ["ws_0", "ws_6h", "sin_0", "cos_0", "ti_0", "ti_1h", "tp_0",
                      "h_sin", "h_cos", "m_sin", "m_cos", "x", "y", "elev"]], axis=1).astype(np.float32)


def targets(m2rows):
    return {v: np.stack([m2rows[f"y_{v}_{h}"].values for h in HORIZONS], axis=1).astype(np.float32)
            for v in ("ws", "wd", "ti", "tp")}


def test_rows(s, n_cutoffs=None, seed=0, split="test"):
    """Test (or val=2021) anchor rows. With n_cutoffs, sub-sample whole timestamps (all turbines at
    each sampled cutoff), which is what a farm-level multivariate forecaster consumes."""
    m2 = s["m2"]
    if split == "test":
        r = m2[m2["is_test"]]
    elif split == "val":
        r = m2[m2["year"] == 2021]
    else:
        raise ValueError(split)
    if n_cutoffs:
        g = np.sort(r["gidx"].unique())
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(g, size=min(n_cutoffs, len(g)), replace=False))
        r = r[r["gidx"].isin(pick)]
    return r.sort_values(["gidx", "tidx"]).reset_index(drop=True)
