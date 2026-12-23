import re, sys
s = open(sys.argv[1]).read()
def sub_between(s, start, end, new, keep_end=True):
    i = s.index(start); j = s.index(end, i)
    return s[:i] + new + (s[j:] if keep_end else s[j + len(end):])

s = s.replace('keywords: "Physics-Informed Neural Networks, Wind Farm Control, Wake Steering, TCN, Deep Learning"',
              'keywords: "Physics-Informed Neural Networks, Wind Farm Control, Wake Steering, TCN, Chronos-2, Deep Learning"')

# ---- section 1: diagram replaces the text pipeline box; datasets condensed
S1 = '''#pop.column-box(heading: "1. Motivation, Data & End-to-End Pipeline")[
    Clustered turbines lose substantial power to upstream wakes. Steering them needs *(i)* a differentiable power & uncertainty twin (*Model 1*), *(ii)* calibrated multi-horizon forecasts of every turbine's inputs (*Model 2*), and *(iii)* a controller that turns forecasts into yaw set-points under uncertainty (*Model 3*).

    #figure(
      image("figs/fig0_architecture.svg", width: 100%),
      caption: [End-to-end pipeline. Model 1 is trained on normal-operation rows only, then frozen and reused as the power simulator that scores Model 2 and evaluates every Model 3 decision. SMARTEOLE is used only to validate the wake engine.],
    )

    *Split:* strictly out-of-time `Train <= 2020 | Val == 2021 | Test >= 2022`. *Penmanshiel:* $D = 82"m"$, $59"m"$ hub, 5.10M M1 / 2.61M M2 rows; *Kelmarsh:* $D = 92"m"$, 68.5 / 78.5 m hubs, 2.08M / 1.07M rows; *SMARTEOLE:* 7 × MM82, SMV6 $->$ SMV5 at 3.70 D. *No leakage:* set-point, pitch, RPM and potential power are never model inputs.
  ]

  '''
s = sub_between(s, '#pop.column-box(heading: "1. Motivation', '#pop.column-box(heading: "2. Model 1', S1)

# ---- section 3: add Chronos-2 + blend after the M2 table; shrink fig2
s = s.replace('image("figs/fig2_m2_v4_vs_v5_evolution.png", height: 9.0cm,', 'image("figs/fig2_m2_v4_vs_v5_evolution.png", height: 5.0cm,')
CH = '''
    *Chronos-2 foundation model + blend.* Chronos-2 (28 M params) fine-tuned with a whole farm as one multivariate group, archived NWP as known-future covariate and a power-sensitivity-weighted loss; blended with `v5-OPT REAL-NWP` via per-horizon weights fitted on 2021. Pow UT through frozen `M1`, mean over 10m–6h:

    #align(center)[
      #table(
        columns: (2.2fr, 1fr, 1fr, 1fr),
        inset: (x: 4pt, y: 3.5pt),
        align: (left, center, center, center),
        stroke: (x, y) => if y == 0 { (bottom: 1.5pt + rgb("#1f4e79")) } else { (bottom: 0.4pt + luma(200)) },
        fill: (x, y) => if y == 0 { rgb("#eaf1f7") } else if y == 5 { rgb("#eefbf0") } else { none },
        [*Model (`Test >= 2022`)*], [*Penmanshiel*], [*Kelmarsh*], [*Mean*],
        [Persistence], [371.2 kW], [315.2 kW], [343.2 kW],
        [Chronos-2 zero-shot + NWP], [317.7], [260.7], [289.2],
        [Chronos-2 fine-tuned + NWP], [282.1], [239.5], [260.8],
        [`v5-OPT REAL-NWP`], [268.6], [232.2], [250.4],
        [*Blend (Chronos-2 ⊕ v5-OPT)*], [*266.2*], [*229.3*], [*247.7*],
      )
    ]
'''
box3b = '#pop.column-box(heading: "3b. Chronos-2 Foundation Model as Model 2")[\n' + CH.replace("*Chronos-2 foundation model + blend.* ", "") + '  ]\n\n  '
i = s.index('#pop.column-box(heading: "4. Out-of-Time')
s = s[:i] + box3b + s[i:]

# ---- section 5: rewritten around the audited engine and forecast-driven controller
S5 = '''#pop.column-box(heading: "5. Model 3: Forecast-Driven, Uncertainty-Aware Wake Steering (Offline Sim)")[
    - *Wake-engine audit:* the SMARTEOLE-fitted `HybridWakeFarmV2` fit our farms' *unsteered* SCADA worse than no wakes at all (skill −31 % / −23 %): wakes ~2× too deep, yaw-deflection sign reversed. Re-calibrated per farm on ≤ 2020 SCADA: skill +9.5 % / +19.3 % on 2022+.
    - *Field check (SMARTEOLE, full campaign):* measured pair gain *+1.31 %* (95 % CI −0.2…+3.4 %) vs. re-calibrated engine *+1.44 %* (original +4.6 %). This supersedes the earlier `TrajectoryPolicyPINN` +2.7–3.3 % (hand-picked 600-step window, original engine).
    - *Controller:* every 10 min (or 1 h), yaw offsets (±20°) maximise *expected* farm power over the forecast's own error (3 × 5 Gauss–Hermite, calibrated on 2021) with small yaw/move penalties; power from frozen `M1`. Scored causally on 200 random 24 h test days per farm against the *realised* inflow.

    #align(center)[
      #table(
        columns: (1.0fr, 1.9fr, 1.0fr, 1.0fr),
        inset: (x: 4pt, y: 3.0pt),
        align: (left, left, center, center),
        stroke: (x, y) => if y == 0 { (bottom: 1.5pt + rgb("#1f4e79")) } else { (bottom: 0.4pt + luma(200)) },
        fill: (x, y) => if y == 0 { rgb("#eaf1f7") } else if y == 2 or y == 7 { rgb("#eefbf0") } else { none },
        [*Decision every*], [*Information source*], [*Penmanshiel*], [*Kelmarsh*],
        [10 min], [Perfect foresight (upper bound)], [+0.86 %], [+2.87 %],
        [10 min], [*Blend (Chronos-2 ⊕ v5-OPT)*], [*+0.39 %*], [*+2.07 %*],
        [10 min], [`v5-OPT REAL-NWP`], [+0.38 %], [+2.04 %],
        [10 min], [Chronos-2 fine-tuned], [+0.30 %], [+2.03 %],
        [10 min], [Persistence (look-up table)], [+0.37 %], [+2.04 %],
        [1 h], [Perfect foresight], [+0.50 %], [+2.18 %],
        [1 h], [*Blend*], [*+0.15 %*], [*+1.30 %*],
        [1 h], [Persistence], [+0.13 %], [+1.14 %],
      )
    ]

    #figure(
      image("figs/fig7_m3_forecast_steering.png", height: 6.0cm, width: 100%, fit: "contain"),
      caption: [Simulated farm energy gain vs. no steering (`Test >= 2022`, 3–25 m/s). (a) by information source and decision interval; (b) the same blend decisions re-scored with a deliberately wrong simulator.],
    )
  ]

  '''
s = sub_between(s, '#pop.column-box(heading: "5. Model 3', '#pop.column-box(heading: "6. Key Findings', S5)

# ---- section 6: findings 3 and 4 replaced, Chronos finding added
i = s.index('3. *Real-Time Smooth Control:*'); j = s.index(']', s.index('*offline simulations*'))
s = s[:i] + '''3. *Foundation-Model Forecaster:* fine-tuning Chronos-2 with NWP cuts its power error 10 % (289 → 261 kW); the blend matches or beats `v5-OPT` in all 12 farm × horizon cells (247.7 vs 250.4 kW).
    4. *Honest Wake-Steering Gains:* +0.39 % (Penmanshiel) / +2.07 % (Kelmarsh) simulated energy, positive under every simulator mismatch tested; forecasts matter most for hourly set-points (Kelmarsh +1.30 % vs +1.14 % persistence).
    5. *Epistemic Boundary:* Models 1 & 2 are verified on held-out 2022–2024 data (archived NWP is mildly optimistic at 3–6 h). Model 3 gains are *offline simulations*; SMARTEOLE bounds wake deflection only to ±50 %, so an on/off field test is next. Pitch control needs a pitch-aware Model 1.
  ''' + s[j:]
open(sys.argv[2], "w").write(s)

s = open(sys.argv[2]).read()
i = s.index('#figure(\n      image("figs/fig3_m1_m2_training_dynamics.png"'); j = s.index(')\n', s.index('caption:', i)) + 2
s = s[:i] + s[j:]
s = s.replace('image("figs/fig1_m1_comparison_and_calibration.png", height: 8.2cm,', 'image("figs/fig1_m1_comparison_and_calibration.png", height: 5.0cm,')
s = s.replace("Strict `Val == 2021` monitoring prevented late-epoch overfitting", "Strict `Val == 2021` monitoring (validation NLL) prevented late-epoch overfitting")
open(sys.argv[2], "w").write(s)
s = open(sys.argv[2]).read()
s = s.replace('image("figs/fig4_farm_layouts_and_ct.png", height: 6.8cm,', 'image("figs/fig4_farm_layouts_and_ct.png", height: 5.4cm,')
s = s.replace('image("figs/fig7_m3_forecast_steering.png", height: 6.0cm,', 'image("figs/fig7_m3_forecast_steering.png", height: 5.6cm,')
s = s.replace("1. *Near-Noise-Floor Power Modeling:* Adding `era5_gust10`, `era5_shear`, `era5_veer`, and physics-conditioned `sig_net` yields 2.2%–2.8% rated RMSE (30.8–39.2 kW MAE) with calibrated uncertainty on 2.15M unseen test rows.",
              "1. *Near-Noise-Floor Power Modeling:* ERA5 gust/shear/veer + physics-conditioned `sig_net` give 2.2%–2.8% rated RMSE (30.8–39.2 kW MAE) with calibrated uncertainty on 2.15M unseen test rows.")
open(sys.argv[2], "w").write(s)
s = open(sys.argv[2]).read()
for o, n in [('fig4_farm_layouts_and_ct.png", height: 5.4cm,', 'fig4_farm_layouts_and_ct.png", height: 5.0cm,'),
             ('fig7_m3_forecast_steering.png", height: 5.6cm,', 'fig7_m3_forecast_steering.png", height: 5.2cm,'),
             ("2. *Solving Operational NWP Collapse:* Horizon-specific NWP gating + NWP–SCADA discrepancy trained on 2017–2021 archived forecasts cuts 6h power RMSE by 47.8% (Penmanshiel) and 47.9% (Kelmarsh) vs. persistence while preserving 10m accuracy.",
              "2. *Solving Operational NWP Collapse:* horizon-specific NWP gating + NWP–SCADA discrepancy (2017–2021 archived forecasts) cut 6h power RMSE by 47.8% / 47.9% vs. persistence, keeping 10m accuracy."),
             ("4. *Honest Wake-Steering Gains:* +0.39 % (Penmanshiel) / +2.07 % (Kelmarsh) simulated energy, positive under every simulator mismatch tested; forecasts matter most for hourly set-points (Kelmarsh +1.30 % vs +1.14 % persistence).",
              "4. *Honest Wake-Steering Gains:* +0.39 % (Penmanshiel) / +2.07 % (Kelmarsh) simulated energy, positive under every simulator mismatch tested; forecasts help most for hourly set-points."),
             ("This supersedes the earlier `TrajectoryPolicyPINN` +2.7–3.3 % (hand-picked 600-step window, original engine).",
              "Supersedes the earlier `TrajectoryPolicyPINN` +2.7–3.3 % (hand-picked window, original engine).")]:
    assert o in s, o[:60]; s = s.replace(o, n)
open(sys.argv[2], "w").write(s)
s = open(sys.argv[2]).read()
o = 'image("figs/fig2_m2_v4_vs_v5_evolution.png", height: 5.0cm, width: 100%, fit: "contain")'
assert o in s; s = s.replace(o, 'image("figs/fig2_m2_v4_vs_v5_evolution_1x4.png", width: 100%)')
open(sys.argv[2], "w").write(s)
s = open(sys.argv[2]).read()
for o, n in [
    ('image("figs/fig1_m1_comparison_and_calibration.png", height: 5.0cm, width: 100%, fit: "contain"),\n      caption: [Model 1 `v3_reg` test RMSE vs. baselines, empirical vs. predicted curves, and `sig_net` calibration (`Test >= 2022`).],',
     'image("figs/fig1_m1_1x4.png", width: 100%),\n      caption: [Model 1 `v3_reg`: (a) test RMSE vs. baselines, (b) empirical vs. predicted power curves, (c) `sig_net` calibration (`Test >= 2022`), (d) out-of-time validation NLL on 2021 (early stopping at the minimum).],'),
    ('image("figs/fig7_m3_forecast_steering.png", height: 5.2cm, width: 100%, fit: "contain"),\n      caption: [Simulated farm energy gain vs. no steering (`Test >= 2022`, 3–25 m/s). (a) by information source and decision interval; (b) the same blend decisions re-scored with a deliberately wrong simulator.],',
     'image("figs/fig7_m3_forecast_steering.png", width: 100%),\n      caption: [(a) Simulated farm energy gain vs. no steering by information source and decision interval (`Test >= 2022`, 3–25 m/s); (b) the same blend decisions re-scored with a deliberately wrong simulator; (c, d) SMARTEOLE field test, SMV6 steered: measured pair gain vs. engine prediction from the logged offsets (95 % bootstrap CI).],'),
]:
    assert o in s, o[:50]; s = s.replace(o, n)
open(sys.argv[2], "w").write(s)
s = open(sys.argv[2]).read()
lines = s.split("\n")
for i, l in enumerate(lines):
    if l.strip().startswith("Combines an analytical density-"):
        lines[i] = "    Combines a density- & yaw-aware aerodynamic prior (19 features incl. `era5_gust10`, `era5_shear`, `era5_veer`, humid air density `era5_rho`) with a 4-block SiLU ResNet (`hidden=128`) and a physics-conditioned variance head `sig_net` (fed `p_base/P_rated`, `u_iec/20`); 2-fold expanding-window CV + Optuna + EMA + early stopping:"
    if l.strip().startswith("`ForecasterV5TCN` jointly forecasts"):
        lines[i] = "    `ForecasterV5TCN` forecasts wind speed, direction, `TI` and temperature (10m–6h): 3-layer dilated causal TCN (6h window), `2 × RegResBlock(96)`, Ornstein–Uhlenbeck mean reversion, season × diurnal modulation, 24h/72h synoptic context and *horizon-specific NWP weights + NWP–SCADA discrepancy* (archived 2017–2021 NWP), then Stage-2 *3-pt Unscented Power-NLL* fine-tuning through frozen `M1 v3_reg`:"
s = "\n".join(lines)
s = s.replace('fig4_farm_layouts_and_ct.png", height: 5.0cm,', 'fig4_farm_layouts_and_ct.png", height: 4.4cm,')
open(sys.argv[2], "w").write(s)
# ======== plain-language rewrite of sections 2 and 5 (for readers new to the codebase and the domain)
s = open(sys.argv[2]).read()
EQ = lambda m: "#align(center)[#text(size: 1.0em)[$ " + m + " $]]"
S2 = """#pop.column-box(heading: "2. Model 1: How Much Power Does a Turbine Make Right Now?")[
    Predicts a turbine's power *and how sure it is* from the weather it feels now: wind speed and direction, yaw, turbulence, temperature, pressure, humidity, gusts, shear and veer (change with height), position, time of day. A textbook power curve does most of the work; networks learn the correction and the uncertainty $sigma$:
    """ + EQ('hat(P) = underbrace(P_"rated" S(u (rho"/"1.225)^(1"/"3)) cos^p gamma, "physics: power curve, air density, yaw") + underbrace(f_theta (bold(x)), "learned correction")') + """
    Loss (Gaussian negative log-likelihood) punishes a wrong prediction *and* a wrong confidence:
    """ + EQ('cal(L)_1 = 1/N sum_i [ log sigma_i + (P_i - hat(P)_i)^2 "/" (2 sigma_i^2) ]') + """
    *Reading:* error 46 / 58 kW of 2,050 kW rated (2–3 %), 22–32 % below a look-up table; 66–70 % of test points fall inside $plus.minus sigma$ (ideal 68 %).

    #figure(
      image("figs/fig1_m1_1x4.png", width: 100%),
      caption: [Model 1 (test 2022–24): (a) error vs. baselines, (b) power curves, (c) predicted $sigma$ vs. actual error, (d) 2021 validation loss; training stops at its minimum.],
    )
  ]

  """
s = sub_between(s, '#pop.column-box(heading: "2. Model 1', '#pop.column-box(heading: "3. Model 2', S2)
S5 = """#pop.column-box(heading: "5. Model 3: Steering Wakes by Turning Turbines (Offline Sim)")[
    *Idea:* each turbine leaves a slow *wake*; yawing an upstream turbine a few degrees costs it a little power but pushes its wake off the turbines behind.
    *Simulator:* physical wake model (wakes widen, depth from thrust, bent by yaw) → Model 1. The inherited version made wakes ~2× too deep and bent them the wrong way (fit *worse than no wakes*); re-fitted by least squares to each farm's data it beats no-wakes by 9.5 % / 19.3 % and matches the real SMARTEOLE steering test (+1.44 % vs. *+1.31 %* measured; inherited +4.6 %).
    *Every 10 min*, yaw offsets $gamma_i in [-20 degree, 20 degree]$ by gradient ascent on:
    """ + EQ('max_gamma bb(E)_epsilon [ sum_i hat(P)_i (gamma | hat(u) + epsilon_u, hat(theta) + epsilon_theta) ] - lambda_1 sum_i gamma_i^2 - lambda_2 sum_i (gamma_i - gamma_i^"prev")^2') + """
    averaged over Model 2's error in $u$ and $theta$, so it steers less when unsure; $lambda$ terms penalise large angles and yaw wear. *Reading:* *+0.39 %* energy (Penmanshiel), *+2.07 %* (Kelmarsh), positive even with a wrong simulator; forecasts pay off for hourly set-points; perfect foresight ≈ 2× gain. Replaces the earlier `TrajectoryPolicyPINN` +2.7–3.3 % (hand-picked window).

    #figure(
      image("figs/fig7_m3_forecast_steering.png", width: 100%),
      caption: [(a) Simulated gain by information source and decision interval (test 2022–24); (b) re-scored with a wrong wake model; (c, d) SMARTEOLE: measured vs. simulated gain of the steered pair (95 % CI).],
    )
  ]

  """
s = sub_between(s, '#pop.column-box(heading: "5. Model 3', '#pop.column-box(heading: "6. Key Findings', S5)
s = s.replace("1. *Near-Noise-Floor Power Modeling:* ERA5 gust/shear/veer + physics-conditioned `sig_net` give",
              "1. *Near-Noise-Floor Power Modeling:* adding gusts, wind shear and veer plus a physics-aware uncertainty head gives")
s = s.replace("""    Department of Computer Science and Informatics \\
    Faculty of Electrical Engineering, University of Sarajevo""",
              """    Department of Computer Science and Informatics, Faculty of Electrical Engineering, University of Sarajevo""")
open(sys.argv[2], "w").write(s)

s = open(sys.argv[2]).read()
for o, n in [
  ("1. *Near-Noise-Floor Power Modeling:* adding gusts, wind shear and veer plus a physics-aware uncertainty head gives 2.2%–2.8% rated RMSE (30.8–39.2 kW MAE) with calibrated uncertainty on 2.15M unseen test rows.",
   "1. *Near-Noise-Floor Power Modeling:* with gusts, shear and veer as inputs, 2.2–2.8 % rated RMSE and calibrated uncertainty on 2.15M unseen test rows."),
  ("4. *Honest Wake-Steering Gains:* +0.39 % (Penmanshiel) / +2.07 % (Kelmarsh) simulated energy, positive under every simulator mismatch tested; forecasts help most for hourly set-points.",
   "4. *Honest Wake Steering:* +0.39 % / +2.07 % simulated energy with a simulator validated on a real steering test."),
  ("5. *Epistemic Boundary:* Models 1 & 2 are verified on held-out 2022–2024 data (archived NWP is mildly optimistic at 3–6 h). Model 3 gains are *offline simulations*; SMARTEOLE bounds wake deflection only to ±50 %, so an on/off field test is next. Pitch control needs a pitch-aware Model 1.",
   "5. *Epistemic Boundary:* Models 1 & 2 are verified on held-out 2022–24 data; Model 3 gains are *offline simulations*, so an on/off field test is next. Pitch control needs a pitch-aware Model 1."),
  ("Chronos-2 (28 M params) fine-tuned with a whole farm as one multivariate group, archived NWP as known-future covariate and a power-sensitivity-weighted loss; blended with `v5-OPT REAL-NWP` via per-horizon weights fitted on 2021. Pow UT through frozen `M1`, mean over 10m–6h:",
   "Chronos-2 (28 M params) fine-tuned on whole farms with NWP as known-future input, blended with `v5-OPT` (weights fit on 2021). Power error through frozen `M1`, mean over 10m–6h:"),
]:
    assert o in s, o[:60]
    s = s.replace(o, n)
open(sys.argv[2], "w").write(s)
s = open(sys.argv[2]).read()
for o, n in [
  ("""    *Split:* strictly out-of-time `Train <= 2020 | Val == 2021 | Test >= 2022`. *Penmanshiel:* $D = 82"m"$, $59"m"$ hub, 5.10M M1 / 2.61M M2 rows; *Kelmarsh:* $D = 92"m"$, 68.5 / 78.5 m hubs, 2.08M / 1.07M rows; *SMARTEOLE:* 7 × MM82, SMV6 $->$ SMV5 at 3.70 D. *No leakage:* set-point, pitch, RPM and potential power are never model inputs.""",
   """    *Split:* train ≤ 2020 · validate 2021 · test 2022–24 (strictly out of time). Rotors 82 m (Penmanshiel) / 92 m (Kelmarsh), 7.2M clean rows. Set-point, pitch, RPM and potential power are never inputs."""),
  ("""    Predicts a turbine's power *and how sure it is* from the weather it feels now: wind speed and direction, yaw, turbulence, temperature, pressure, humidity, gusts, shear and veer (change with height), position, time of day. A textbook power curve does most of the work; networks learn the correction and the uncertainty $sigma$:""",
   """    Predicts a turbine's power *and how sure it is* from the weather it feels now (wind speed and direction, yaw, turbulence, temperature, pressure, humidity, gusts, shear and veer) and its position. A textbook power curve does most of the work; networks learn the correction and the uncertainty $sigma$:"""),
]:
    assert o in s, o[:60]; s = s.replace(o, n)
open(sys.argv[2], "w").write(s)
s = open(sys.argv[2]).read()
o = '''    Loss (Gaussian negative log-likelihood) punishes a wrong prediction *and* a wrong confidence:
    #align(center)[#text(size: 1.0em)[$ cal(L)_1 = 1/N sum_i [ log sigma_i + (P_i - hat(P)_i)^2 "/" (2 sigma_i^2) ] $]]'''
n = '''    *Loss* (Gaussian negative log-likelihood) $cal(L)_1 = 1/N sum_i [ log sigma_i + (P_i - hat(P)_i)^2 "/" (2 sigma_i^2) ]$ punishes a wrong prediction *and* a wrong confidence.'''
assert o in s; s = s.replace(o, n)
for f in ['image("figs/fig1_m1_1x4.png", width: 100%)', 'image("figs/fig2_m2_v4_vs_v5_evolution_1x4.png", width: 100%)']:
    assert f in s; s = s.replace(f, f.replace("100%", "94%"))
open(sys.argv[2], "w").write(s)
s = open(sys.argv[2]).read()
o = '''(Gaussian negative log-likelihood) $cal(L)_1 = 1/N sum_i [ log sigma_i + (P_i - hat(P)_i)^2 "/" (2 sigma_i^2) ]$ punishes'''
assert o in s
s = s.replace(o, '''(Gaussian negative log-likelihood): #box($cal(L)_1 = 1/N sum_i [ log sigma_i + (P_i - hat(P)_i)^2 "/" (2 sigma_i^2) ]$); it punishes''')
open(sys.argv[2], "w").write(s)
s = open(sys.argv[2]).read()
o = '''(2 sigma_i^2) ]$); it punishes'''
assert o in s; s = s.replace(o, '''(2 sigma_i^2) ]$), which punishes''')
open(sys.argv[2], "w").write(s)
# ======== section 4 in plain language
s = open(sys.argv[2]).read()
S4 = '''#pop.column-box(heading: "4. Honest Evaluation & the Two Farms")[
    *No peeking at the future.* Every model trains on ≤ 2020, is tuned on 2021 and is scored once on 2022–24. Training longer makes the 2021 score worse (Fig. 2d), so we keep the best 2021 checkpoint. *Uncertainty you can trust:* when Model 2 says "68 % chance the wind lands within $plus.minus sigma$", it does so 68–72 % of the time. *From power to wakes:* a wake's strength depends on how hard the rotor pushes back on the wind (thrust $C_T$), which no sensor logs; momentum theory reads it off Model 1's power curve ($C_T approx 0.75$ at 7 m/s), and Model 3's wake simulator uses it.

    #figure(
      image("figs/fig4_farm_layouts_and_ct.png", height: 6.2cm, width: 100%, fit: "contain"),
      caption: [The two farms: Penmanshiel (14 turbines, hilly coastal site) and Kelmarsh (6 turbines, 2.9–5.3 rotor diameters apart, two hub heights), and the thrust curve $C_T(V)$ derived from Model 1.],
    )
  ]

  '''
s = sub_between(s, '#pop.column-box(heading: "4. Out-of-Time', '#pop.column-box(heading: "5. Model 3', S4)
open(sys.argv[2], "w").write(s)
s = open(sys.argv[2]).read()
for d in "123":
    s = s.replace(f"Model {d}'s", f"Model {d}’s")
s = s.replace("it does so 68–72 % of the time", "it does so 68–72~% of the time")
open(sys.argv[2], "w").write(s)
# ======== section 3 text (readable for ML researchers) + footer
s = open(sys.argv[2]).read()
lines = s.split("\n")
for i, l in enumerate(lines):
    if l.strip().startswith("`ForecasterV5TCN` forecasts"):
        lines[i] = "    Predicts each turbine's wind speed, direction, turbulence and temperature 10 min–6 h ahead, each with a Gaussian $sigma$. A causal dilated TCN reads the last 6 h of SCADA; the wind mean blends current wind $u_0$ with its 6-h mean $u_\"6h\"$ per horizon (mean reversion), plus daily/seasonal, learned and NWP corrections (per-horizon weights on forecast minus now). Trained on Gaussian NLL, then fine-tuned on the NLL of *power* by pushing forecasts through frozen Model 1 (3-point unscented transform):"
        break
else:
    raise SystemExit("section 3 line not found")
s = "\n".join(lines)
o = "*Wind Farm Control PINN* — PAAI Poster | Reproducible Pipeline: Penmanshiel (14× MM82) + Kelmarsh (6× MM92) + SMARTEOLE (7× MM82)"
assert o in s
s = s.replace(o, "*LosPollos Wind Farm Control PINN*, MPVI Poster, 23.12.2026 #link(\"https://github.com/lilhast1/LosPollosWind.git\")[https://github.com/lilhast1/LosPollosWind.git]")
open(sys.argv[2], "w").write(s)
s = open(sys.argv[2]).read()
for o, n in [("temperature 10 min–6 h ahead", "temperature 10~min–6~h ahead"),
             ("MPVI Poster, 23.12.2026 #link(", "MPVI Poster, 23.12.2026 \\ #link(")]:
    assert o in s; s = s.replace(o, n)
open(sys.argv[2], "w").write(s)
# ======== footer: centred project name, date marker + QR code on the right
s = open(sys.argv[2]).read()
i = s.index("#pop.bottom-box()[")
FOOT = '''#pop.bottom-box()[
  #grid(
    columns: (1fr, auto, 1fr),
    align: (left + horizon, center + horizon, right + horizon),
    [],
    [*LosPollos Wind Farm Control PINN* · MPVI Poster],
    [#text(font: "DejaVu Sans Mono", size: 0.7em, fill: luma(200))[23.12.2026] #h(0.8em) #box(baseline: 35%, fill: white, inset: 4pt, image("figs/qrcode.png", height: 3.0cm, scaling: "pixelated"))],
  )
]
'''
s = s[:i] + FOOT
open(sys.argv[2], "w").write(s)
s = open(sys.argv[2]).read()
o = '#pop.column-box(heading: "3. Model 2 (v5-OPT): Multi-Horizon Atmospheric & Power Forecaster")'
assert o in s
s = s.replace(o, '#pop.column-box(heading: "3. Model 2: What Will the Wind Do in the Next 6 Hours?")')
open(sys.argv[2], "w").write(s)
