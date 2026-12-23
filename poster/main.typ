#import "@preview/peace-of-posters:0.6.0" as pop

#set page(
  "a0",
  margin: (x: 1.0cm, top: 0.8cm, bottom: 0.8cm),
  flipped: false,
)
#pop.set-poster-layout(pop.layout-a0)
#pop.set-theme(pop.uni-fr)

// Master font size tuned for single-page A0 fit
#set text(size: 15.5pt, font: "Liberation Sans")
#let box-spacing = 0.65em
#set columns(gutter: 1.0em)
#set block(spacing: box-spacing)
#pop.update-poster-layout(spacing: box-spacing)

// Clean, compact table and caption sizing
#show table: set text(size: 11pt)
#show figure.caption: set text(size: 10.5pt, fill: luma(50))
#show figure: set block(spacing: 0.4em)

#pop.title-box(
  "Physics-Informed Neural Networks for Multi-Horizon Wind Forecasting & Risk-Aware Wake-Steering Control",
  authors: [
    Tarik Hastor, Ali Ljaljak, Zakir Šehić, Edin Živojević \
    #text(size: 0.65em, fill: rgb("#d4d4d4"))[{thastor1, aljaljak2, zsehic1, ezivojevic1}\@etf.unsa.ba]
  ],
  institutes: [
    Department of Computer Science and Informatics, Faculty of Electrical Engineering, University of Sarajevo
  ],
  keywords: "Physics-Informed Neural Networks, Wind Farm Control, Wake Steering, TCN, Chronos-2, Deep Learning",
  // logo: image("etf-logo.png", width: 85%),
)

#columns(2, [

  // ============================================================================
  // LEFT COLUMN: Motivation, Model 1, Model 2
  // ============================================================================
  #pop.column-box(heading: "1. Motivation, Data & End-to-End Pipeline")[
    Clustered turbines lose substantial power to upstream wakes. Steering them needs *(i)* a differentiable power & uncertainty twin (*Model 1*), *(ii)* calibrated multi-horizon forecasts of every turbine's inputs (*Model 2*), and *(iii)* a controller that turns forecasts into yaw set-points under uncertainty (*Model 3*).

    #figure(
      image("figs/fig0_architecture.svg", width: 100%),
      caption: [End-to-end pipeline. Model 1 is trained on normal-operation rows only, then frozen and reused as the power simulator that scores Model 2 and evaluates every Model 3 decision. SMARTEOLE is used only to validate the wake engine.],
    )

    *Split:* train ≤ 2020 · validate 2021 · test 2022–24 (strictly out of time). Rotors 82 m (Penmanshiel) / 92 m (Kelmarsh), 7.2M clean rows. Set-point, pitch, RPM and potential power are never inputs.
  ]

  #pop.column-box(heading: "2. Model 1: How Much Power Does a Turbine Make Right Now?")[
    Predicts a turbine's power *and how sure it is* from the weather it feels now (wind speed and direction, yaw, turbulence, temperature, pressure, humidity, gusts, shear and veer) and its position. A textbook power curve does most of the work; networks learn the correction and the uncertainty $sigma$:
    #align(center)[#text(size: 1.0em)[$ hat(P) = underbrace(P_"rated" S(u (rho"/"1.225)^(1"/"3)) cos^p gamma, "physics: power curve, air density, yaw") + underbrace(f_theta (bold(x)), "learned correction") $]]
    *Loss* (Gaussian negative log-likelihood): #box($cal(L)_1 = 1/N sum_i [ log sigma_i + (P_i - hat(P)_i)^2 "/" (2 sigma_i^2) ]$), which punishes a wrong prediction *and* a wrong confidence.
    *Reading:* error 46 / 58 kW of 2,050 kW rated (2–3 %), 22–32 % below a look-up table; 66–70 % of test points fall inside $plus.minus sigma$ (ideal 68 %).

    #figure(
      image("figs/fig1_m1_1x4.png", width: 94%),
      caption: [Model 1 (test 2022–24): (a) error vs. baselines, (b) power curves, (c) predicted $sigma$ vs. actual error, (d) 2021 validation loss; training stops at its minimum.],
    )
  ]

  #pop.column-box(heading: "3. Model 2: What Will the Wind Do in the Next 6 Hours?")[
    Predicts each turbine's wind speed, direction, turbulence and temperature 10~min–6~h ahead, each with a Gaussian $sigma$. A causal dilated TCN reads the last 6 h of SCADA; the wind mean blends current wind $u_0$ with its 6-h mean $u_"6h"$ per horizon (mean reversion), plus daily/seasonal, learned and NWP corrections (per-horizon weights on forecast minus now). Trained on Gaussian NLL, then fine-tuned on the NLL of *power* by pushing forecasts through frozen Model 1 (3-point unscented transform):

    #align(center)[
      #text(size: 20pt)[
        $ mu_("ws", k) = "clamp"(alpha_k u_0 + (1 - alpha_k) u_"6h" + Delta_"wide" + Delta_"season×diurnal" + Delta_"deep" + w_k^T x_"NWP,k", 0, 35) $
      ]
    ]

    #align(center)[
      #table(
        columns: (1.2fr, 1.6fr, 1.1fr, 1.1fr, 1.1fr, 1.0fr, 1.2fr),
        inset: (x: 4pt, y: 3.5pt),
        align: (left, left, center, center, center, center, center),
        stroke: (x, y) => if y == 0 { (bottom: 1.5pt + rgb("#1f4e79")) } else { (bottom: 0.4pt + luma(200)) },
        fill: (x, y) => if y == 0 { rgb("#eaf1f7") } else if y == 3 or y == 6 { rgb("#eefbf0") } else { none },
        [*Farm*], [*Mode (`Test >= 2022`)*], [*10m ws*], [*1h ws*], [*6h ws*], [*6h wd*], [*6h Pow UT*],
        [Penmanshiel], [Persistence / HGB], [0.846 / 0.795], [1.641 / 1.530], [3.214 / 2.799], [— / 30.1°], [614.7 kW],
        [Penmanshiel], [`v4-REAL-NWP` (zero-shot)], [1.193], [1.594], [1.719], [15.4°], [351.9 kW],
        [Penmanshiel], [`v5-OPT CAUSAL`], [0.798], [1.434], [2.566], [27.5°], [478.6 kW],
        [Penmanshiel], [*`v5-OPT REAL-NWP`*], [*0.796*], [*1.360*], [*1.607*], [*14.3°*], [*320.7 kW*],
        [Kelmarsh], [Persistence / HGB], [— / 0.666], [— / 1.144], [— / 1.859], [— / 27.6°], [521.8 kW],
        [Kelmarsh], [`v5-OPT CAUSAL`], [0.666], [1.072], [1.703], [25.7°], [406.9 kW],
        [Kelmarsh], [*`v5-OPT REAL-NWP`*], [*0.665*], [*1.020*], [*1.135*], [*13.2°*], [*272.0 kW*],
      )
    ]

    #figure(
      image("figs/fig2_m2_v4_vs_v5_evolution_1x4.png", width: 94%),
      caption: [Model 2 `v4 -> v5-OPT` evolution: eliminates short-horizon NWP collapse and beats `ERA5` proxy (`1h–6h`).],
    )
  ]

  #colbreak()

  // ============================================================================
  // RIGHT COLUMN: Validation Dynamics, Layouts, Model 3, Findings
  // ============================================================================
  #pop.column-box(heading: "3b. Chronos-2 Foundation Model as Model 2")[

    Chronos-2 (28 M params) fine-tuned on whole farms with NWP as known-future input, blended with `v5-OPT` (weights fit on 2021). Power error through frozen `M1`, mean over 10m–6h:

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
  ]

  #pop.column-box(heading: "4. Honest Evaluation & the Two Farms")[
    *No peeking at the future.* Every model trains on ≤ 2020, is tuned on 2021 and is scored once on 2022–24. Training longer makes the 2021 score worse (Fig. 2d), so we keep the best 2021 checkpoint. *Uncertainty you can trust:* when Model 2 says "68 % chance the wind lands within $plus.minus sigma$", it does so 68–72~% of the time. *From power to wakes:* a wake's strength depends on how hard the rotor pushes back on the wind (thrust $C_T$), which no sensor logs; momentum theory reads it off Model 1’s power curve ($C_T approx 0.75$ at 7 m/s), and Model 3’s wake simulator uses it.

    #figure(
      image("figs/fig4_farm_layouts_and_ct.png", height: 6.2cm, width: 100%, fit: "contain"),
      caption: [The two farms: Penmanshiel (14 turbines, hilly coastal site) and Kelmarsh (6 turbines, 2.9–5.3 rotor diameters apart, two hub heights), and the thrust curve $C_T(V)$ derived from Model 1.],
    )
  ]

  #pop.column-box(heading: "5. Model 3: Steering Wakes by Turning Turbines (Offline Sim)")[
    *Idea:* each turbine leaves a slow *wake*; yawing an upstream turbine a few degrees costs it a little power but pushes its wake off the turbines behind.
    *Simulator:* physical wake model (wakes widen, depth from thrust, bent by yaw) → Model 1. The inherited version made wakes ~2× too deep and bent them the wrong way (fit *worse than no wakes*); re-fitted by least squares to each farm's data it beats no-wakes by 9.5 % / 19.3 % and matches the real SMARTEOLE steering test (+1.44 % vs. *+1.31 %* measured; inherited +4.6 %).
    *Every 10 min*, yaw offsets $gamma_i in [-20 degree, 20 degree]$ by gradient ascent on:
    #align(center)[#text(size: 1.0em)[$ max_gamma bb(E)_epsilon [ sum_i hat(P)_i (gamma | hat(u) + epsilon_u, hat(theta) + epsilon_theta) ] - lambda_1 sum_i gamma_i^2 - lambda_2 sum_i (gamma_i - gamma_i^"prev")^2 $]]
    averaged over Model 2’s error in $u$ and $theta$, so it steers less when unsure; $lambda$ terms penalise large angles and yaw wear. *Reading:* *+0.39 %* energy (Penmanshiel), *+2.07 %* (Kelmarsh), positive even with a wrong simulator; forecasts pay off for hourly set-points; perfect foresight ≈ 2× gain. Replaces the earlier `TrajectoryPolicyPINN` +2.7–3.3 % (hand-picked window).

    #figure(
      image("figs/fig7_m3_forecast_steering.png", width: 100%),
      caption: [(a) Simulated gain by information source and decision interval (test 2022–24); (b) re-scored with a wrong wake model; (c, d) SMARTEOLE: measured vs. simulated gain of the steered pair (95 % CI).],
    )
  ]

  #pop.column-box(heading: "6. Key Findings & Epistemic Scope")[
    1. *Near-Noise-Floor Power Modeling:* with gusts, shear and veer as inputs, 2.2–2.8 % rated RMSE and calibrated uncertainty on 2.15M unseen test rows.
    2. *Solving Operational NWP Collapse:* horizon-specific NWP gating + NWP–SCADA discrepancy (2017–2021 archived forecasts) cut 6h power RMSE by 47.8% / 47.9% vs. persistence, keeping 10m accuracy.
    3. *Foundation-Model Forecaster:* fine-tuning Chronos-2 with NWP cuts its power error 10 % (289 → 261 kW); the blend matches or beats `v5-OPT` in all 12 farm × horizon cells (247.7 vs 250.4 kW).
    4. *Honest Wake Steering:* +0.39 % / +2.07 % simulated energy with a simulator validated on a real steering test.
    5. *Epistemic Boundary:* Models 1 & 2 are verified on held-out 2022–24 data; Model 3 gains are *offline simulations*, so an on/off field test is next. Pitch control needs a pitch-aware Model 1.
  ]

])

#pop.bottom-box()[
  #grid(
    columns: (1fr, auto, 1fr),
    align: (left + horizon, center + horizon, right + horizon),
    [],
    [*LosPollos Wind Farm Control PINN* · MPVI Poster],
    [#text(font: "DejaVu Sans Mono", size: 0.7em, fill: luma(200))[23.12.2026] #h(0.8em) #box(baseline: 35%, fill: white, inset: 4pt, image("figs/qrcode.png", height: 3.0cm, scaling: "pixelated"))],
  )
]
