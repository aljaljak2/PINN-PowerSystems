"""Archived NWP (Open-Meteo historical-forecast API) for a farm, same recipe as lospollos.ipynb cell 43.
   python -m lpw.fetch_nwp kelmarsh 2018 2024"""
import os, sys, time, requests
import numpy as np, pandas as pd
from .farm import W, TS

farm, y0, y1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
st = pd.read_csv(os.path.join(W, "hf", farm, f"{farm.capitalize()}_WT_static.csv")).dropna(subset=["Latitude"])
lat, lon = float(st.Latitude.mean()), float(st.Longitude.mean())
VARS = ["wind_speed_100m", "wind_direction_100m", "temperature_2m", "relative_humidity_2m", "pressure_msl", "wind_gusts_10m"]
dfs = []
for yr in range(y0, y1 + 1):
    for att in range(5):
        try:
            r = requests.get("https://historical-forecast-api.open-meteo.com/v1/forecast", params={
                "latitude": lat, "longitude": lon, "start_date": f"{yr}-01-01", "end_date": f"{yr}-12-31",
                "hourly": ",".join(VARS), "wind_speed_unit": "ms", "timezone": "UTC"}, timeout=120)
            r.raise_for_status(); break
        except Exception as e:
            print("retry", yr, e); time.sleep(20 * (att + 1))
    d = pd.DataFrame(r.json()["hourly"])
    d[TS] = pd.to_datetime(d.pop("time"), utc=True).dt.tz_localize(None)
    print(yr, len(d), "valid ws100:", int(d.wind_speed_100m.notna().sum()), flush=True)
    dfs.append(d)
raw = pd.concat(dfs, ignore_index=True).drop_duplicates(TS).set_index(TS).sort_index().dropna()
rad = np.deg2rad(raw["wind_direction_100m"].values)
raw["u100"], raw["v100"] = raw["wind_speed_100m"].values * np.sin(rad), raw["wind_speed_100m"].values * np.cos(rad)
grid = pd.date_range(f"{y0}-01-01", f"{y1}-12-31 23:50", freq="10min")
interp = raw[["u100", "v100", "temperature_2m", "relative_humidity_2m", "pressure_msl", "wind_gusts_10m"]].reindex(
    raw.index.union(grid)).interpolate(method="time").ffill().bfill().reindex(grid)
ws100 = np.hypot(interp["u100"], interp["v100"])
out = pd.DataFrame({TS: grid,
    "era5_ws100": ws100.astype(np.float32),
    "era5_sin100": np.where(ws100 > 1e-6, interp["u100"] / ws100, 0.0).astype(np.float32),
    "era5_cos100": np.where(ws100 > 1e-6, interp["v100"] / ws100, 1.0).astype(np.float32),
    "era5_t2m": interp["temperature_2m"].values.astype(np.float32), "era5_rh": interp["relative_humidity_2m"].values.astype(np.float32),
    "era5_msl": interp["pressure_msl"].values.astype(np.float32), "era5_gust10": interp["wind_gusts_10m"].values.astype(np.float32)})
fp = os.path.join(W, "parquet/era5", f"{farm}_nwp_hist_full_10min.parquet")
out.to_parquet(fp, index=False); print("wrote", fp, out.shape)
old = os.path.join(W, "parquet/era5", f"{farm}_nwp_hist_10min.parquet")
if os.path.exists(old):
    o = pd.read_parquet(old).set_index(TS); n = out.set_index(TS).reindex(o.index).dropna()
    print("overlap with existing file:", len(n), "rows; max |diff| per col:", (n - o.reindex(n.index)).abs().max().round(3).to_dict())
