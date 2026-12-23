"""LosPollosWind poster: full-project architecture diagram (SVG). Coordinates are hand-laid on a 2600x1560 canvas."""
import html, sys

W, H = 2600, 1500
FONT = "Liberation Sans, Helvetica Neue, Helvetica, Arial, sans-serif"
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

# ------------------------------------------------------------- compact single-column variant (no results row)
W = 1640
S, TS = 15, 16.5          # body / card-title size
COL = {"src": (16, 290), "cln": (346, 300), "m1": (686, 290), "m2": (1016, 300), "m3": (1356, 268)}
HDR = {"src": ("1", "Data"), "cln": ("2", "Cleaning"), "m1": ("3", "Model 1 · Power"), "m2": ("4", "Model 2 · Forecast"), "m3": ("5", "Model 3 · Control")}
PT = 118
a("<defs>")
for col in {MUTED, "#b45309", *[v[0] for v in C.values()]}:
    a(f'<marker id="ah_{col[1:]}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
      f'<path d="M0,0 L10,5 L0,10 z" fill="{col}"/></marker>')
a("</defs>")
BG_AT = len(out)
PANEL_AT = len(out)
for k, (x, w) in COL.items():
    acc = C[k][0]
    a(f'<circle cx="{x + 18}" cy="34" r="16" fill="{acc}"/>')
    txt(x + 18, 41, HDR[k][0], 18, "#fff", True, "middle")
    txt(x + 42, 42, HDR[k][1], 21, acc, True)

def cc(k, y, title, body=None, bullets=None, fill="#ffffff", size=S):
    x, w = COL[k]
    return card(x + 10, y, w - 20, title, body, C[k][0], size=size, pad=12, title_size=TS, bullets=bullets, fill=fill)

# 1 data
y = PT + 12; srcs = []
for t, b, f in [("Wind-farm SCADA", "Penmanshiel 14 + Kelmarsh 6 turbines, 10-min, 2016–2024: wind, direction, vane, power, temperature, status logs.", "#fff"),
                ("ERA5 reanalysis", "Pressure, humidity, gusts, shear, veer, air density.", "#fff"),
                ("Archived NWP", "Open-Meteo forecasts of 100 m wind and temperature: the known future.", "#fff"),
                ("Farm layout", "Positions, elevation, rotor diameter.", "#fff")]:
    y0 = y; y = cc("src", y, t, [b], fill=f); srcs.append((y0 + y) / 2); y += 10
y0 = y; y = cc("src", y, "SMARTEOLE field test", ["Deliberately yawed turbine pair with logged offsets (France)."], fill="#fffbeb"); smart_bot = y
src_bot = y

# 2 cleaning
k = "cln"; x, w = COL[k]; acc = C[k][0]
y = PT + 12
y = cc(k, y, "Normal-operation mask", ["Rows dropped from Model 1 training:"], ["stops & curtailment events", "limiting power set-points", "farm-wide power caps", "commissioning, sensor drift", "missing wind or power"])
y += 10
y = cc(k, y, "Feature build", ["sin/cos direction, TI = σ/ū, |vane|, position, time encodings, air density; ERA5 + NWP on the 10-min clock."])
y += 14
grid_y = y + 18
pill(x + 10, y, w - 20, 36, "Full 10-min grid", acc, 15.5, fill="#fff", tcolor=acc)
y = para(x + 16, y + 36 + 19, "every timestamp, gaps kept (M2, M3)", w - 32, 13.5, MUTED) + 4
clean_y = y + 18
pill(x + 10, y, w - 20, 36, "M1-clean table · 7.2 M rows", acc, 15.5)
y += 36
cln_bot = y

# 3 model 1
k = "m1"; x, w = COL[k]; acc = C[k][0]
y = PT + 12
y = cc(k, y, "Physics-informed net", ["Power and its uncertainty per turbine from 19 current inputs."])
y += 10
bx, bw = x + 10, w - 20
rect(bx, y, bw, 196, "#fff", LINE, 1.2, 12)
hw = bw / 2 - 18
for i, (t, l1, l2) in enumerate([("Physics prior", "power curve", "× cos(yaw)ᵖ"), ("Residual net", "4 blocks × 128", "learns the rest")]):
    xx = bx + 12 + i * (hw + 12)
    rect(xx, y + 14, hw, 76, "#eff6ff", acc, 1.4, 9)
    txt(xx + hw / 2, y + 36, t, 14.5, acc, True, "middle")
    txt(xx + hw / 2, y + 56, l1, 13, INK, anchor="middle"); txt(xx + hw / 2, y + 74, l2, 13, INK, anchor="middle")
cy_ = y + 112
for i in range(2):
    xx = bx + 12 + i * (hw + 12) + hw / 2
    arrow([(xx, y + 90), (xx, cy_), (bx + bw / 2 + (14 if i else -14), cy_)], acc, 2.2, head=False)
a(f'<circle cx="{bx + bw / 2}" cy="{cy_}" r="13" fill="#fff" stroke="{acc}" stroke-width="2.2"/>')
txt(bx + bw / 2, cy_ + 7, "+", 19, acc, True, "middle")
arrow([(bx + bw / 2, cy_ + 13), (bx + bw / 2, cy_ + 34)], acc, 2.2)
pill(bx + 30, cy_ + 38, bw - 60, 36, "Power P̂ ± σ", acc, 15.5)
y += 196 + 10
y = cc(k, y, "Then frozen", ["Becomes the power simulator: scores Model 2, evaluates every Model 3 decision."])
m1_bot = y

# 4 model 2
k = "m2"; x, w = COL[k]; acc = C[k][0]
y = PT + 12
y = cc(k, y, "Inputs 10 min … 6 h ahead", ["Wind speed ± σ, direction, TI, temperature for every turbine, from history + NWP."])
y += 10
half = (w - 20 - 10) / 2
yA = card(x + 10, y, half, "TCN", ["Causal dilated convs + NWP decoder (team M2 v5)."], acc, size=13.5, pad=10, title_size=15)
yB = card(x + 10 + half + 10, y, half, "Chronos-2", ["28 M foundation model, fine-tuned, NWP as future input."], acc, size=13.5, pad=10, title_size=15)
yy = max(yA, yB)
mx = x + w / 2
arrow([(x + 10 + half / 2, yA), (x + 10 + half / 2, yy + 16), (mx - 8, yy + 16), (mx - 8, yy + 32)], acc, 2.2)
arrow([(x + 20 + 1.5 * half, yB), (x + 20 + 1.5 * half, yy + 16), (mx + 8, yy + 16), (mx + 8, yy + 32)], acc, 2.2)
y = yy + 36
pill(x + 24, y, w - 48, 36, "Blend · weights fit on 2021", acc, 15)
y += 36 + 10
score_y0 = y
y = cc(k, y, "Scored on the end task", ["Forecasts → frozen Model 1 → power error vs measured."])
score_y = (score_y0 + y) / 2
m2_bot = y

# 5 model 3
k = "m3"; x, w = COL[k]; acc = C[k][0]
y = PT + 12; st = {}
for i, (t, b) in enumerate([("Free-stream inflow", "Undo wakes in the forecast winds."),
                            ("Wake engine", "Super-Gaussian + yaw deflection, calibrated per farm."),
                            ("Optimise yaw", "Every 10 min, ±20° offsets maximising expected farm power over forecast error."),
                            ("Evaluate", "Each turbine through frozen Model 1.")]):
    y0 = y; y = cc(k, y, f"{i + 1}. {t}", [b]); st[t] = (y0 + y) / 2
    if i < 3: arrow([(x + w / 2, y + 1), (x + w / 2, y + 11)], acc, 2.2); y += 12
y += 10
val_y0 = y
y = cc(k, y, "Field check", ["SMARTEOLE pair gain: measured +1.3 %, our engine +1.4 %."], fill="#fffbeb")
val_y = (val_y0 + y) / 2
y += 12
pill(x + 16, y, w - 32, 36, "Yaw set-points", acc, 15.5)
y += 36
m3_bot = y

PB = max(src_bot, cln_bot, m1_bot, m2_bot, m3_bot) + 14
out[PANEL_AT:PANEL_AT] = [f'<rect x="{x}" y="{PT}" width="{w}" height="{PB - PT}" rx="14" fill="{C[k][1]}"/>' for k, (x, w) in COL.items()]

R = lambda k: COL[k][0] + COL[k][1]
for sy in srcs:
    arrow([(R("src") - 8, sy), (COL["cln"][0] + 6, sy)], MUTED, 2.2)
# clean table -> M1
arrow([(R("cln") - 10, clean_y), (COL["m1"][0] + 8, clean_y)], C["cln"][0], 3)
# grid -> bus -> M2, M3
BUS = 84
arrow([(R("cln") - 10, grid_y), (R("cln") + 20, grid_y), (R("cln") + 20, BUS), (COL["m2"][0] + 40, BUS), (COL["m2"][0] + 40, PT + 8)], C["cln"][0], 3)
arrow([(COL["m2"][0] + 40, BUS), (COL["m3"][0] + 40, BUS), (COL["m3"][0] + 40, PT + 8)], C["cln"][0], 3)
label(COL["m1"][0] + COL["m1"][1] / 2 + 20, BUS + 5, "full grid + ERA5 + NWP", C["cln"][0], 12.5)
# M2 -> M3 forecasts
fy = st["Free-stream inflow"]
arrow([(R("m2") - 10, fy), (COL["m3"][0] + 8, fy)], C["m2"][0], 3.5)
# M1 -> M2 scoring
arrow([(R("m1") - 10, score_y), (COL["m2"][0] + 8, score_y)], C["m1"][0], 3, dash="8 5")
# M1 -> M3 evaluate via lane
L1, L2 = PB + 22, PB + 48
ex = COL["m3"][0] - 14
arrow([(R("m1") - 50, m1_bot), (R("m1") - 50, L1), (ex, L1), (ex, st["Evaluate"]), (COL["m3"][0] + 8, st["Evaluate"])], C["m1"][0], 3, dash="8 5")
label(COL["m2"][0] + COL["m2"][1] / 2, L1 + 5, "frozen Model 1 = power simulator", C["m1"][0], 12.5)
sx = COL["src"][0] + COL["src"][1] / 2
arrow([(sx, smart_bot), (sx, L2), (ex - 18, L2), (ex - 18, val_y), (COL["m3"][0] + 8, val_y)], "#b45309", 2.6, dash="2 5")
label(COL["cln"][0] + COL["cln"][1] / 2, L2 + 5, "validation only", "#b45309", 12.5)
H = int(L2 + 24)
out[BG_AT:BG_AT] = [f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
out.insert(0, f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">')
a("</svg>")
open(sys.argv[1], "w").write("\n".join(out))
