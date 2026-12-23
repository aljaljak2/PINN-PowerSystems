"""Poster Figure 5: Model 3 results, 1 x 4 (gain by source | wrong-model robustness | SMARTEOLE per sector | SMARTEOLE mean)."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "kaggle/working/results"
d = pd.concat([pd.read_csv(f"{R}/m3_{f}_{t}.csv").assign(tag=t) for f in ["penmanshiel", "kelmarsh"] for t in ["d1_cos", "d6_cos"]])
sm = pd.read_csv(f"{R}/m3_smarteole_sectors_full.csv")
plt.rcParams.update({"font.size": 13})
fig, ax = plt.subplots(1, 4, figsize=(26, 4.9), gridspec_kw={"width_ratios": [1.6, 1.0, 1.25, 0.8]})
src = ["persistence", "c2", "m2", "blend", "oracle"]; lab = ["persistence", "Chronos-2 FT", "TCN (M2)", "blend", "perfect\nforesight"]
x = np.arange(len(src)); w = 0.2
cols = {("penmanshiel", "d1_cos"): "#2563eb", ("penmanshiel", "d6_cos"): "#93c5fd", ("kelmarsh", "d1_cos"): "#c2410c", ("kelmarsh", "d6_cos"): "#fdba74"}
names = {("penmanshiel", "d1_cos"): "Penmanshiel, every 10 min", ("penmanshiel", "d6_cos"): "Penmanshiel, every 1 h",
         ("kelmarsh", "d1_cos"): "Kelmarsh, every 10 min", ("kelmarsh", "d6_cos"): "Kelmarsh, every 1 h"}
for i, k in enumerate(cols):
    s = d[(d.farm == k[0]) & (d.tag == k[1]) & (d.engine == "nominal")].set_index("source").gain_pct.reindex(src)
    ax[0].bar(x + (i - 1.5) * w, s.values, w, color=cols[k], label=names[k])
    for xi, v in zip(x + (i - 1.5) * w, s.values): ax[0].text(xi, v + 0.04, f"{v:.2f}", ha="center", fontsize=9.5)
ax[0].set_xticks(x, lab); ax[0].set_ylabel("simulated farm energy gain (%)"); ax[0].legend(fontsize=10.5, frameon=False, loc="upper left")
ax[0].set_title("(a) Gain by information source (test 2022–2024)", fontsize=13.5, loc="left")
eng = ["nominal", "wake_depth_x0.7", "deflection_x0.5"]; el = ["calibrated\nengine", "wakes 30 %\nshallower", "deflection\nhalved"]
for i, (f, c) in enumerate([("penmanshiel", "#2563eb"), ("kelmarsh", "#c2410c")]):
    s = d[(d.farm == f) & (d.tag == "d1_cos") & (d.source == "blend")].set_index("engine").gain_pct.reindex(eng)
    xx = np.arange(3) + (i - 0.5) * 0.36
    ax[1].bar(xx, s.values, 0.36, color=c, label=f.capitalize())
    for xi, v in zip(xx, s.values): ax[1].text(xi, v + 0.04, f"{v:.2f}", ha="center", fontsize=9.5)
ax[1].set_xticks(range(3), el); ax[1].legend(fontsize=10.5, frameon=False)
ax[1].set_title("(b) Blend, re-scored with a wrong wake model", fontsize=13.5, loc="left")
# (c) SMARTEOLE per 3-degree sector
mid = sm["sector"].str.extract(r"\((\d+), (\d+)\]").astype(float).mean(1)
ax[2].plot(mid, sm["measured_gain_%"], "o", color="#111827", ms=7, label="measured (field)")
ax[2].plot(mid, sm["penmanshiel_calib_%"], "-s", color="#c2410c", lw=2.5, label="re-calibrated engine")
ax[2].plot(mid, sm["smarteole_params_%"], "--^", color="#9ca3af", lw=2, label="original engine")
ax[2].set_xlabel("wind direction (°)"); ax[2].set_ylabel("SMV5+SMV6 pair gain (%)"); ax[2].legend(fontsize=10.5, frameon=False)
ax[2].set_title("(c) SMARTEOLE field test, per 3° sector", fontsize=13.5, loc="left")
# (d) campaign means
vals = [1.31, 1.44, 4.58]; labs = ["measured", "re-calibrated\nengine", "original\nengine"]; cc = ["#111827", "#c2410c", "#9ca3af"]
ax[3].bar(range(3), vals, 0.6, color=cc)
ax[3].errorbar([0], [1.31], yerr=[[1.31 + 0.22], [3.43 - 1.31]], fmt="none", ecolor="#6b7280", capsize=8, lw=2)
for i, v in enumerate(vals): ax[3].text(i + (0.12 if i == 0 else 0), v + 0.12, f"+{v:.2f} %", ha="left" if i == 0 else "center", fontsize=11)
ax[3].set_xticks(range(3), labs); ax[3].set_ylim(-0.4, 5.4); ax[3].set_ylabel("mean pair gain (%)")
ax[3].set_title("(d) Full campaign (476 steered bins)", fontsize=13.5, loc="left")
for a in ax:
    a.spines[["top", "right"]].set_visible(False); a.axhline(0, color="k", lw=0.8)
plt.tight_layout(); plt.savefig("poster/figs/fig7_m3_forecast_steering.png", dpi=220)
