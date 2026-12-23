"""LosPollosWind poster: full-project architecture diagram (SVG). Coordinates are hand-laid on a 2600x1560 canvas."""
import html, sys

W, H = 2600, 1500
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
INK, MUTED, LINE = "#0f172a", "#475569", "#94a3b8"
C = {  # stage accent, panel tint
    "src": ("#475569", "#f1f5f9"),
    "cln": ("#0f766e", "#ecfdf5"),
    "m1": ("#1d4ed8", "#eff6ff"),
    "m2": ("#7c3aed", "#f5f3ff"),
    "m3": ("#c2410c", "#fff7ed"),
}
out = []
def a(s): out.append(s)
def esc(t): return html.escape(t, quote=False)

def text_w(t, size, bold=False):
    return len(t) * size * (0.55 if bold else 0.475)

def wrap(t, size, width, bold=False):
    words, lines, cur = t.split(" "), [], ""
    for w_ in words:
        nxt = (cur + " " + w_).strip()
        if text_w(nxt, size, bold) > width and cur:
            lines.append(cur); cur = w_
        else:
            cur = nxt
    if cur: lines.append(cur)
    return lines

def txt(x, y, t, size=16, color=INK, bold=False, anchor="start", italic=False):
    fw = "700" if bold else "400"
    st = ' font-style="italic"' if italic else ""
    a(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{fw}" fill="{color}" text-anchor="{anchor}"{st}>{esc(t)}</text>')

def para(x, y, t, width, size=16, color=INK, bold=False, lh=1.3, bullet=False):
    """Wrapped paragraph; returns y after it. Bullets get a hanging indent."""
    ind = size * 0.95 if bullet else 0
    lines = wrap(t, size, width - ind, bold)
    for i, ln in enumerate(lines):
        if bullet and i == 0:
            txt(x, y, "•", size, color, True)
        txt(x + ind, y, ln, size, color, bold)
        y += size * lh
    return y

def rect(x, y, w, h, fill="#fff", stroke=LINE, sw=1.5, r=14, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

def card(x, y, w, title, body, accent, size=15.5, pad=16, fill="#ffffff", title_size=18.5, bullets=None, min_h=0):
    """White card with an accent bar; body = list of paragraphs, bullets = list of bullet strings. Returns bottom y."""
    # measure first
    def layout(draw):
        yy = y + pad + title_size
        if draw: txt(x + pad + 6, yy, title, title_size, accent, True)
        yy += 10
        for p in body or []:
            if draw: yy = para(x + pad + 6, yy + size, p, w - 2 * pad - 6, size, INK) - size
            else: yy += len(wrap(p, size, w - 2 * pad - 6)) * size * 1.3
            yy += 4
        for b in bullets or []:
            if draw: yy = para(x + pad + 6, yy + size, b, w - 2 * pad - 6, size, INK, bullet=True) - size
            else: yy += len(wrap(b, size, w - 2 * pad - 6 - size * 0.95)) * size * 1.3
            yy += 2
        return yy + pad - 2
    h = max(layout(False) - y, min_h)
    rect(x, y, w, h, fill, LINE, 1.2, 12)
    a(f'<rect x="{x}" y="{y + 10}" width="5" height="{h - 20}" rx="2.5" fill="{accent}"/>')
    layout(True)
    return y + h

def arrow(pts, color=MUTED, sw=3, dash=None, head=True):
    d = "M " + " L ".join(f"{px},{py}" for px, py in pts)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    mk = f' marker-end="url(#ah_{color[1:]})"' if head else ""
    a(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round"{da}{mk}/>')

def pill(x, y, w, h, t, color, size=14.5, fill=None, tcolor="#fff", bold=True):
    rect(x, y, w, h, fill or color, color, 1.5, h / 2)
    txt(x + w / 2, y + h / 2 + size * 0.36, t, size, tcolor, bold, "middle")

def label(x, y, t, color, size=14, anchor="middle"):
    tw = text_w(t, size, True) + 16
    x0 = x - tw / 2 if anchor == "middle" else x
    rect(x0, y - size - 3, tw, size + 10, "#ffffff", color, 1.2, 6)
    txt(x0 + tw / 2, y + 1, t, size, color, True, "middle")

def bars(x, y, w, rows, color, unit, vmax, size=14.5, bar_h=20, gap=9, label_w=170, hi=None, fmt="{:.0f}"):
    """Horizontal bar chart; rows = [(label, value)]; hi = set of labels drawn in the accent colour."""
    bw = w - label_w - 70
    for i, (lb, v) in enumerate(rows):
        yy = y + i * (bar_h + gap)
        strong = hi is not None and lb in hi
        txt(x + label_w - 10, yy + bar_h * 0.72, lb, size, INK if strong else MUTED, strong, "end")
        L = max(2, bw * v / vmax)
        a(f'<rect x="{x + label_w}" y="{yy}" width="{L:.1f}" height="{bar_h}" rx="4" fill="{color if strong else "#cbd5e1"}"/>')
        txt(x + label_w + L + 8, yy + bar_h * 0.72, fmt.format(v) + unit, size, INK if strong else MUTED, strong)
    return y + len(rows) * (bar_h + gap) - gap

# ------------------------------------------------------------------------------------------------------------- canvas
a(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">')
a("<defs>")
for col in {MUTED, *[v[0] for v in C.values()]}:
    a(f'<marker id="ah_{col[1:]}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">'
      f'<path d="M0,0 L10,5 L0,10 z" fill="{col}"/></marker>')
a("</defs>")
a(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

# title
txt(40, 78, "LosPollosWind — from raw SCADA to forecast-driven wake steering", 46, INK, True)
txt(40, 120, "Penmanshiel (14 × Senvion MM82) and Kelmarsh (6 × Senvion MM92), 2.05 MW turbines · 10-minute data 2016–2024 · "
              "train ≤ 2020 · validation 2021 · test 2022–2024", 21, MUTED)

# columns
COL = {"src": (40, 380), "cln": (500, 430), "m1": (1010, 440), "m2": (1530, 500), "m3": (2110, 450)}
HDR = {"src": ("1", "Data sources"), "cln": ("2", "Cleaning & alignment"), "m1": ("3", "Model 1 · Power"),
       "m2": ("4", "Model 2 · Input forecast"), "m3": ("5", "Model 3 · Control")}
SUB = {"src": "what we start from", "cln": "what the models may learn from", "m1": "inputs → turbine power",
       "m2": "inputs now → inputs in 10 min … 6 h", "m3": "forecasts → yaw set-points"}
PT = 300
PANEL_AT = len(out)
for k, (x, w) in COL.items():
    acc, tint = C[k]
    a(f'<circle cx="{x + 24}" cy="{182}" r="20" fill="{acc}"/>')
    txt(x + 24, 190, HDR[k][0], 22, "#fff", True, "middle")
    txt(x + 54, 191, HDR[k][1], 26, acc, True)
    txt(x + 54, 218, SUB[k], 16.5, MUTED, italic=True)

# ---------------------------------------------------------------------------------------------------- 1. sources
x, w = COL["src"]; acc = C["src"][0]; cx, cw = x + 14, w - 28
y = PT + 16
srcs = []
y0 = y; y = card(cx, y, cw, "Wind-farm SCADA", ["Per turbine, every 10 min: wind speed & its std-dev, direction, nacelle vane, power, temperature, set-points."], acc, bullets=["Status / curtailment event logs"]); srcs.append((y0 + y) / 2); y += 14
y0 = y; y = card(cx, y, cw, "ERA5 reanalysis", ["Hourly pressure, humidity, gusts, wind shear & veer, air density → resampled to 10 min."], acc); srcs.append((y0 + y) / 2); y += 14
y0 = y; y = card(cx, y, cw, "Archived NWP forecasts", ["Open-Meteo historical-forecast archive: 100 m wind, temperature, pressure, gusts — what was known about the future at forecast time."], acc); srcs.append((y0 + y) / 2); y += 14
y0 = y; y = card(cx, y, cw, "Farm layout", ["Turbine coordinates, ground elevation, rotor diameter."], acc); srcs.append((y0 + y) / 2); y += 14
y0 = y; y = card(cx, y, cw, "SMARTEOLE field test", ["Public wake-steering campaign: an upstream turbine yawed on purpose, logged offsets, downstream power measured."], acc, fill="#fffbeb"); smart_y = (y0 + y) / 2; smart_bot = y
src_right = x + w

# ---------------------------------------------------------------------------------------------------- 2. cleaning
x, w = COL["cln"]; acc = C["cln"][0]; cx, cw = x + 14, w - 28
y = PT + 16
y = card(cx, y, cw, "Normal-operation mask", ["A 10-min row is excluded from power-model training if:"], acc, bullets=[
    "turbine stopped or curtailed (status log)",
    "power set-point idle or limiting, or lost production to curtailment",
    "farm-wide power cap (flat power at ≥ 13 m/s)",
    "commissioning period / unlogged 2016 cap",
    "anemometer-drift episodes (3 turbines)",
    "wind speed or power missing"])
y += 14
y = card(cx, y, cw, "Feature build", ["Direction → sin/cos · turbulence TI = σ/ū · |vane| · position & elevation · hour/season encoding · "
                                      "air-density factor · ERA5 & NWP joined on the 10-min clock."], acc)
y += 22
# two products
grid_y = y + 20
pill(cx, y, cw, 40, "Full 10-min farm grid", acc, 17, fill="#ffffff", tcolor=acc)
y += 40; y = para(cx + 8, y + 22, "every timestamp, all turbines, gaps kept as missing — forecasting and control need unbroken history", cw - 16, 14.5, MUTED) - 4
y += 14
clean_tab_y = y + 20
pill(cx, y, cw, 40, "M1-clean table", acc, 17)
y += 40; y = para(cx + 8, y + 22, "5.1 M (Penmanshiel) + 2.1 M (Kelmarsh) rows of normal operation", cw - 16, 14.5, MUTED)
cln_right = x + w

# sources -> cleaning arrows
for sy in srcs:
    arrow([(src_right + 4, sy), (COL["cln"][0] - 6, sy)], MUTED, 2.5)

# ---------------------------------------------------------------------------------------------------- 3. model 1
x, w = COL["m1"]; acc = C["m1"][0]; cx, cw = x + 14, w - 28
y = PT + 16
y_card = y
y = card(cx, y, cw, "Physics-informed power network (PINN)", ["Predicts each turbine's power and its uncertainty from its current inputs."], acc)
y += 14
# mini block diagram
bx, by, bw = cx, y, cw
rect(bx, by, bw, 330, "#ffffff", LINE, 1.2, 12)
yy = by + 26
txt(bx + bw / 2, yy, "19 inputs + learned turbine ID", 15.5, INK, True, "middle")
txt(bx + bw / 2, yy + 20, "wind speed, direction, TI, temperature, pressure,", 14, MUTED, anchor="middle")
txt(bx + bw / 2, yy + 38, "humidity, gust, shear, veer, position, time", 14, MUTED, anchor="middle")
arrow([(bx + bw / 2, yy + 46), (bx + bw / 2, yy + 72)], acc, 2.5)
# two branches
lx, rx_ = bx + 18, bx + bw / 2 + 8
bwid = bw / 2 - 26
yb = yy + 78
rect(lx, yb, bwid, 92, "#eff6ff", acc, 1.5, 10)
txt(lx + bwid / 2, yb + 26, "Physics prior", 15.5, acc, True, "middle")
txt(lx + bwid / 2, yb + 48, "power curve of", 14, INK, anchor="middle")
txt(lx + bwid / 2, yb + 66, "density-corrected wind", 14, INK, anchor="middle")
a(f'<text x="{lx + bwid / 2}" y="{yb + 84}" font-size="14" fill="{INK}" text-anchor="middle">× cos(yaw)<tspan baseline-shift="super" font-size="10">p</tspan></text>')
rect(rx_, yb, bwid, 92, "#eff6ff", acc, 1.5, 10)
txt(rx_ + bwid / 2, yb + 26, "Residual net", 15.5, acc, True, "middle")
txt(rx_ + bwid / 2, yb + 48, "4 residual blocks,", 14, INK, anchor="middle")
txt(rx_ + bwid / 2, yb + 66, "width 128", 14, INK, anchor="middle")
txt(rx_ + bwid / 2, yb + 84, "learns the correction", 14, INK, anchor="middle")
# plus
ys = yb + 92
arrow([(lx + bwid / 2, ys), (lx + bwid / 2, ys + 24), (bx + bw / 2 - 16, ys + 24)], acc, 2.5, head=False)
arrow([(rx_ + bwid / 2, ys), (rx_ + bwid / 2, ys + 24), (bx + bw / 2 + 16, ys + 24)], acc, 2.5, head=False)
a(f'<circle cx="{bx + bw / 2}" cy="{ys + 24}" r="15" fill="#fff" stroke="{acc}" stroke-width="2.5"/>')
txt(bx + bw / 2, ys + 31, "+", 22, acc, True, "middle")
arrow([(bx + bw / 2, ys + 39), (bx + bw / 2, ys + 66)], acc, 2.5)
pill(bx + 40, ys + 70, bw - 80, 40, "Power P̂ (kW)  ±  σ", acc, 17)
y = by + 330 + 14
y = card(cx, y, cw, "Role in the project", ["Trained once on the M1-clean table, then frozen. It becomes the power simulator: "
                                           "it scores Model 2's forecasts and evaluates every yaw decision of Model 3."], acc)
m1_mid = (y_card + y) / 2
m1_bot = y

# ---------------------------------------------------------------------------------------------------- 4. model 2
x, w = COL["m2"]; acc = C["m2"][0]; cx, cw = x + 14, w - 28
y = PT + 16
y = card(cx, y, cw, "Forecast every turbine's inputs", ["Wind speed (mean ± σ), direction, turbulence and temperature at 10 min, 30 min, 1 h, 2 h, 3 h and 6 h ahead, "
                                                     "from the recent history plus the weather forecast."], acc)
y += 14
half = (cw - 14) / 2
yA = y
yA_end = card(cx, y, half, "TCN forecaster", ["Causal dilated convolutions over recent history + ERA5; decoder fed by the NWP forecast; Gaussian heads."], acc, size=14.5, title_size=17)
yB_end = card(cx + half + 14, y, half, "Chronos-2, fine-tuned", ["28 M-parameter time-series foundation model; one farm = one group; NWP as known-future input; loss weighted by power sensitivity."], acc, size=14.5, title_size=17)
y = max(yA_end, yB_end)
# merge arrows
mx = cx + cw / 2
arrow([(cx + half / 2, y), (cx + half / 2, y + 22), (mx - 10, y + 22), (mx - 10, y + 40)], acc, 2.5)
arrow([(cx + half + 14 + half / 2, y), (cx + half + 14 + half / 2, y + 22), (mx + 10, y + 22), (mx + 10, y + 40)], acc, 2.5)
y += 44
pill(cx + 30, y, cw - 60, 42, "Blend · per-horizon weights fitted on 2021", acc, 16.5)
y += 42 + 14
y = card(cx, y, cw, "Scored on the end task", ["Forecast inputs → frozen Model 1 → power error vs measured power (\"power-through-M1\" RMSE), not just wind-speed error."], acc)
m2_mid = (PT + y) / 2
m2_scored_y = y - 40
m2_bot = y

# ---------------------------------------------------------------------------------------------------- 5. model 3
x, w = COL["m3"]; acc = C["m3"][0]; cx, cw = x + 14, w - 28
y = PT + 16
steps = [
    ("Free-stream inflow", "Undo the wakes: invert the forecast turbine winds to the wind entering the farm."),
    ("Wake engine", "Super-Gaussian wakes with yaw deflection, re-calibrated on each farm's own unsteered SCADA."),
    ("Optimise yaw", "Every 10 min pick offsets (±20°) for all turbines that maximise expected farm power, "
                     "averaged over the forecast's error spread; small penalties on large offsets and movement."),
    ("Evaluate", "Each turbine's power through frozen Model 1."),
]
step_y = {}
for i, (t, b) in enumerate(steps):
    y0 = y
    y = card(cx, y, cw, f"{i + 1}. {t}", [b], acc)
    step_y[t] = (y0, y)
    if i < len(steps) - 1:
        arrow([(cx + cw / 2, y + 2), (cx + cw / 2, y + 16)], acc, 2.5); y += 18
y += 14
y_val0 = y
y = card(cx, y, cw, "Checked against the field test", ["SMARTEOLE steered pair: measured gain +1.3 %, our engine +1.4 % (original team engine +4.6 %)."], acc, fill="#fffbeb")
y_val1 = y
y += 14
pill(cx + 30, y, cw - 60, 42, "Yaw offset set-points", acc, 17)
m3_out_y = y + 21
# loop arrow from "Optimise" back to wake engine (iterate)
o0, o1 = step_y["Optimise yaw"]; w0, w1 = step_y["Wake engine"]
lxl = cx - 4
arrow([(cx, (o0 + o1) / 2), (lxl - 10, (o0 + o1) / 2), (lxl - 10, (w0 + w1) / 2), (cx - 2, (w0 + w1) / 2)], acc, 2, head=True)

PB = max(smart_bot, m1_bot, m2_bot, m3_out_y + 21, y) + 18
panels = [f'<rect x="{x}" y="{PT}" width="{w}" height="{PB - PT}" rx="18" fill="{C[k][1]}"/>' for k, (x, w) in COL.items()]
out[PANEL_AT:PANEL_AT] = panels
# ----------------------------------------------------------------------------------------------- connecting flows
# M1-clean table -> Model 1
arrow([(cln_right - 14, clean_tab_y), (COL["m1"][0] - 6, clean_tab_y)], C["cln"][0], 3.5)
label((cln_right + COL["m1"][0]) / 2 + 12, clean_tab_y - 12, "train", C["cln"][0], 13)
# full grid -> M2 and M3 via top bus (y=262)
BUS = 262
gx = cln_right - 40
arrow([(cln_right - 14, grid_y), (cln_right + 30, grid_y), (cln_right + 30, BUS), (COL["m2"][0] + 60, BUS), (COL["m2"][0] + 60, PT + 10)], C["cln"][0], 3.5)
arrow([(COL["m2"][0] + 60, BUS), (COL["m3"][0] + 60, BUS), (COL["m3"][0] + 60, PT + 10)], C["cln"][0], 3.5)
label(COL["m1"][0] + COL["m1"][1] / 2, BUS + 6, "full 10-min grid + ERA5 + NWP", C["cln"][0], 14)
# Model 2 -> Model 3 forecasts
f0, f1 = step_y["Free-stream inflow"]
m2r = COL["m2"][0] + COL["m2"][1]
fy = (f0 + f1) / 2
arrow([(m2r - 14, fy), (COL["m3"][0] + 8, fy)], C["m2"][0], 4)
label((m2r + COL["m3"][0]) / 2, fy - 16, "forecasts", C["m2"][0], 13)
# Model 1 -> Model 2 scoring
m1r = COL["m1"][0] + COL["m1"][1]
arrow([(m1r - 14, m2_scored_y), (COL["m2"][0] + 8, m2_scored_y)], C["m1"][0], 3.5, dash="9 6")
label((m1r + COL["m2"][0]) / 2, m2_scored_y - 14, "scores", C["m1"][0], 13)
# Model 1 -> Model 3 evaluate, via lower lane
LANE1 = PB + 32
e0, e1 = step_y["Evaluate"]
m1x = COL["m1"][0] + COL["m1"][1] - 60
arrow([(m1x, m1_bot), (m1x, LANE1), (COL["m3"][0] - 26, LANE1), (COL["m3"][0] - 26, (e0 + e1) / 2), (COL["m3"][0] + 8, (e0 + e1) / 2)], C["m1"][0], 3.5, dash="9 6")
label(COL["m2"][0] + COL["m2"][1] / 2, LANE1 + 6, "frozen Model 1 = power simulator", C["m1"][0], 14)
# SMARTEOLE -> validation, via lane 2
LANE2 = PB + 70
arrow([(COL["src"][0] + COL["src"][1] / 2, smart_bot), (COL["src"][0] + COL["src"][1] / 2, LANE2), (COL["m3"][0] - 48, LANE2),
       (COL["m3"][0] - 48, (y_val0 + y_val1) / 2), (COL["m3"][0] + 8, (y_val0 + y_val1) / 2)], "#b45309", 3, dash="3 6")
label(COL["cln"][0] + COL["cln"][1] / 2, LANE2 + 6, "SMARTEOLE: validation only", "#b45309", 14)
C["smart"] = ("#b45309", "")

# --------------------------------------------------------------------------------------------------- results row
RT, RH = PB + 150, 265
txt(40, RT - 14, "RESULTS · test years 2022–2024, never used for training or tuning", 19, MUTED, True)
def rbox(k, title):
    x, w = COL[k]
    rect(x, RT, w, RH, "#ffffff", C[k][0], 2, 16)
    txt(x + 20, RT + 34, title, 19, C[k][0], True)
    return x + 20, w - 40
bx_, bw_ = rbox("src", "Scale")
yy = RT + 70
for big, small in [("20 turbines", "2 farms, 2.05 MW each"), ("9 years", "of 10-min SCADA"), ("9.5 M", "turbine × 10-min records")]:
    txt(bx_, yy, big, 28, INK, True); txt(bx_ + 175, yy, small, 15.5, MUTED); yy += 52
bx_, bw_ = rbox("cln", "What survives cleaning")
yy = RT + 70
for big, small in [("7.2 M rows", "normal operation for Model 1"), ("100 %", "of timestamps kept for M2/M3"), ("76 %", "of records are normal operation")]:
    txt(bx_, yy, big, 28, INK, True); txt(bx_ + 175, yy, small, 15.5, MUTED); yy += 52
bx_, bw_ = rbox("m1", "Power error with true inputs")
yy = RT + 76
txt(bx_, yy, "50–67 kW", 44, C["m1"][0], True)
yy = para(bx_, yy + 38, "RMSE per turbine ≈ 2.5–3 % of rated power. This is the floor for any input forecast "
                        "driven through Model 1.", bw_, 16, INK)
bx_, bw_ = rbox("m2", "Power error from forecast inputs")
txt(bx_ + 318, RT + 34, "avg 10 min – 6 h", 15, MUTED)
bars(bx_, RT + 58, bw_, [("persistence", 343.2), ("Chronos-2 zero-shot", 289.2), ("Chronos-2 fine-tuned", 260.8),
                         ("TCN + NWP", 250.4), ("Blend", 247.7)], C["m2"][0], " kW", 345, label_w=190, hi={"Blend"})
txt(bx_, RT + RH - 24, "At 6 h: wind speed RMSE 1.1–1.6 m/s, direction error 12–14°.", 15.5, MUTED)
bx_, bw_ = rbox("m3", "Simulated farm energy gain")
rows = [("Kelmarsh", 2.07), ("  perfect foresight", 2.87), ("Penmanshiel", 0.39), ("  perfect foresight", 0.86)]
yy = RT + 58
for i, (lb, v) in enumerate(rows):
    strong = not lb.startswith(" ")
    yb = yy + i * 30
    txt(bx_ + 150, yb + 15, lb.strip() if strong else "perfect foresight", 14.5, INK if strong else MUTED, strong, "end")
    L = (bw_ - 220) * v / 3.0
    a(f'<rect x="{bx_ + 160}" y="{yb}" width="{L:.1f}" height="20" rx="4" fill="{C["m3"][0] if strong else "#fed7aa"}"/>')
    txt(bx_ + 168 + L, yb + 15, f"+{v:.2f} %", 14.5, INK if strong else MUTED, strong)
para(bx_, RT + 212, "Yaw set-points every 10 min using the blended forecast; robust (still positive) when the wake model is deliberately wrong.", bw_, 14.5, MUTED)

# footer / legend
LY = RT + RH + 56
lx = 40
def leg(x, col, dash, t, sw=3.5):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    a(f'<line x1="{x}" y1="{LY - 6}" x2="{x + 46}" y2="{LY - 6}" stroke="{col}" stroke-width="{sw}"{da} marker-end="url(#ah_{col[1:]})"/>')
    txt(x + 58, LY, t, 16, MUTED)
    return x + 58 + text_w(t, 16) + 40
lx = leg(lx, C["cln"][0], None, "data flow")
lx = leg(lx, C["m2"][0], None, "forecasts")
lx = leg(lx, C["m1"][0], "9 6", "frozen Model 1 used as a component")
lx = leg(lx, "#b45309", "3 6", "validation only")
txt(W - 40, LY, "Not yet: pitch / derating control — Model 1 has no pitch input.", 16, MUTED, anchor="end", italic=True)

a("</svg>")
H = int(LY + 34)
out[0] = out[0].replace('height="1500"', f'height="{H}"').replace('0 0 2600 1500', f'0 0 2600 {H}')
out[:] = [l.replace('<rect width="2600" height="1500"', f'<rect width="2600" height="{H}"') for l in out]
open(sys.argv[1], "w").write("\n".join(out))
