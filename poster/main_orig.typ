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
    Department of Computer Science and Informatics \
    Faculty of Electrical Engineering, University of Sarajevo
  ],
  keywords: "Physics-Informed Neural Networks, Wind Farm Control, Wake Steering, TCN, Deep Learning",
  // logo: image("etf-logo.png", width: 85%),
)

#columns(2, [

  // ============================================================================
  // LEFT COLUMN: Motivation, Model 1, Model 2
  // ============================================================================
  #pop.column-box(heading: "1. Motivation, Data & End-to-End Pipeline")[
    Wind turbines operating in clusters lose substantial power to aerodynamic wakes from upstream turbines. Effective wake steering requires *(i)* an accurate, differentiable power & uncertainty twin (*Model 1*), *(ii)* calibrated multi-horizon wind forecasts (*Model 2*), and *(iii)* real-time controllers that avoid excessive yaw-motor wear under directional uncertainty (*Model 3*).

    #align(center)[
  #box(
    fill: rgb("#edf3f8"),
    stroke: 2.5pt + rgb("#1f4e79"),
    radius: 10pt,
    inset: (x: 16pt, y: 14pt),
    width: 85%,
  )[
    #set text(size: 19pt, weight: "bold", fill: rgb("#1f4e79"))
    
    #box(fill: white, stroke: 1.5pt + rgb("#1f4e79"), radius: 6pt, inset: (x: 10pt, y: 8pt))[
      SCADA + ERA5 + NWP ($<= t$)
    ]
    #h(0.4em) $arrow.r$ #h(0.4em)
    #box(fill: white, stroke: 1.5pt + rgb("#1f4e79"), radius: 6pt, inset: (x: 10pt, y: 8pt))[
      Model 2 (`V5TCN`)
    ]
    #h(0.4em) $arrow.r$ #h(0.4em)
    #box(fill: white, stroke: 1.5pt + rgb("#1f4e79"), radius: 6pt, inset: (x: 10pt, y: 8pt))[
      Model 1 + 3D Wake
    ]
    #h(0.4em) $arrow.r$ #h(0.4em)
    #box(fill: white, stroke: 1.5pt + rgb("#1f4e79"), radius: 6pt, inset: (x: 10pt, y: 8pt))[
      Model 3 (`TrajPINN`)
    ]
  ]
]

    - *Datasets (Strictly Out-of-Time `Train <= 2020 | Val == 2021 | Test >= 2022`):*
      - *Penmanshiel (UK):* 14 × Senvion MM82 ($D = 82"m"$, $59"m"$ hub, $2.05"MW"$, 5.10M M1 / 2.61M M2 rows).
      - *Kelmarsh (UK):* 6 × Senvion MM92 ($D = 92"m"$, mixed 68.5 m / 78.5 m hubs, 2.08M M1 / 1.07M M2 rows).
      - *SMARTEOLE (FR):* 7 × MM82 (1-min SCADA + lidar + SMV6 wake steering across SMV6 $->$ SMV5, 3.70 D).
      - *Atmospheric Feeds:* Open-Meteo ERA5 (10-min UTC) & genuine operational NWP (2017–2024, 0 nulls).
    - *Zero-Leakage Hygiene:* Excluded setpoint, pitch, RPM, Potential Power, and `mask_m1` downtime/drift flags.
  ]

  #pop.column-box(heading: "2. Model 1 (v3_reg): Differentiable Power & Uncertainty Twin")[
    Combines an analytical density- & yaw-aware aerodynamic prior (19 exogenous features incl. `era5_gust10`, `era5_shear`, `era5_veer`, and humid air density `era5_rho`) with a 4-block SiLU ResNet (`hidden=128`) and a decoupled, physics-conditioned variance head `sig_net` (96D receiving `p_base/P_rated` and `u_iec/20`), trained via 2-fold expanding-window CV + Optuna + EMA + early stopping:

    #align(center)[
      #text(size: 19.5pt)[
        $ u_"iec" = u_"raw" (rho_"era5" / 1.225)^(1/3), quad mu_"base"(u_"iec", gamma) = P_"rated" sigma((u_"iec" - u_"mid")/u_"scale") sigma(3(u_"iec" - u_"cut")) max(cos gamma, 0.5)^(1.8 + sigma(p_"raw")) $
      ]
    ]

    #align(center)[
      #table(
        columns: (1.5fr, 1.2fr, 1.1fr, 1.0fr, 1.0fr, 1.2fr, 1.0fr),
        inset: (x: 4pt, y: 3.5pt),
        align: (left, center, center, center, center, center, center),
        stroke: (x, y) => if y == 0 { (bottom: 1.5pt + rgb("#1f4e79")) } else { (bottom: 0.4pt + luma(200)) },
        fill: (x, y) => if y == 0 { rgb("#eaf1f7") } else if y == 2 or y == 4 { rgb("#f4faf4") } else { none },
        [*Farm (`Test >= 2022`)*], [*Model*], [*RMSE (kW)*], [*MAE (kW)*], [*NLL*], [*1σ / 2σ*], [*Var R²*],
        [Penmanshiel (1.37M)], [Lookup / HGB], [67.20 / 49.80], [— / 33.70], [— / 5.007], [—], [—],
        [Penmanshiel (1.37M)], [PINN `v2` (16D)], [*45.28*], [30.91], [4.9509], [0.673 / 0.932], [+0.0368],
        [Penmanshiel (1.37M)], [*PINN `v3_reg`*], [45.50], [*30.79*], [*4.9472*], [0.664 / 0.927], [*+0.0687*],
        [Kelmarsh (780k)], [Lookup / HGB], [74.40 / 60.10], [— / 41.10], [— / 5.300], [0.687 / —], [—],
        [Kelmarsh (780k)], [*PINN `v3_reg` (cal)*], [*57.81*], [*39.23*], [*5.2243*], [0.703 / 0.948], [*+0.0648*],
      )
    ]

    #figure(
      image("figs/fig1_m1_comparison_and_calibration.png", height: 8.2cm, width: 100%, fit: "contain"),
      caption: [Model 1 `v3_reg` test RMSE vs. baselines, empirical vs. predicted curves, and `sig_net` calibration (`Test >= 2022`).],
    )
  ]

  #pop.column-box(heading: "3. Model 2 (v5-OPT): Multi-Horizon Atmospheric & Power Forecaster")[
    `ForecasterV5TCN` jointly forecasts wind speed, circular direction, `TI`, and temperature (10m to 6h) using a 3-layer dilated Causal 1D-TCN (6h window), `2 × RegResBlock(96)`, Ornstein–Uhlenbeck mean reversion, 8D season $times$ diurnal modulation, 24h/72h synoptic context, and **horizon-specific NWP weights + NWP–SCADA discrepancy features** trained on genuine archived 2017–2021 NWP, followed by Stage-2 **3-pt Unscented Power-NLL** fine-tuning through frozen `M1 v3_reg`:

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
      image("figs/fig2_m2_v4_vs_v5_evolution.png", height: 9.0cm, width: 100%, fit: "contain"),
      caption: [Model 2 `v4 -> v5-OPT` evolution: eliminates short-horizon NWP collapse and beats `ERA5` proxy (`1h–6h`).],
    )
  ]

  #colbreak()

  // ============================================================================
  // RIGHT COLUMN: Validation Dynamics, Layouts, Model 3, Findings
  // ============================================================================
  #pop.column-box(heading: "4. Out-of-Time Validation & Farm Topologies")[
    Strict `Val == 2021` monitoring prevented late-epoch overfitting (`M1` peaked at Ep 10–21; `M2 S1` at Ep 5–7), keeping `M2 v5-OPT` 1σ coverage aligned around the Gaussian 0.683 ideal (0.685–0.724). Rotor thrust $C_T(V)$ for MM82/MM92 is inverted directly from Model 1 via axial-induction momentum balance (0.727–0.769 at 7 m/s).

    #figure(
      image("figs/fig3_m1_m2_training_dynamics.png", height: 6.8cm, width: 100%, fit: "contain"),
      caption: [(a) `Model 1 v3_reg` out-of-time validation NLL (2021); (b) `Model 2` Stage 1 $arrow.r$ Stage 2 validation `ws_NLL`.],
    )

    #figure(
      image("figs/fig4_farm_layouts_and_ct.png", height: 6.8cm, width: 100%, fit: "contain"),
      caption: [Penmanshiel (14 × MM82), Kelmarsh 3D (6 × MM92, 68.5/78.5 m hubs, 2.93–5.28 D), and M1-derived $C_T(V)$.],
    )
  ]

  #pop.column-box(heading: "5. Model 3: Differentiable Wake Steering & Real-Time Control (Offline Sim)")[
    - *SMARTEOLE Field Calibration (SMV6 $arrow.r$ SMV5, 3.70 D, 207.5°):* Field steering (16°–18°) boosted downstream SMV5 by +19.7% to +27.3% (+5.0% to +7.3% net pair gain). `HybridWakeFarmV2` (Blondel–Cathelain Super-Gaussian + Jiménez deflection + Crespo–Hernández `TI_wake` + `vdamp=0.696` + neural residual) achieves `Test Ratio RMSE = 0.193` (`SMV5 = 162.8 kW`).
    - *Stateful `TrajectoryPolicyPINN`:* Encodes 4 wind-direction Fourier harmonics + `prev_yaw/20`, trained via 16-step contiguous BPTT under 9-pt Gauss–Hermite risk quadrature (`SLEW_W = 2.5`) to avoid post-hoc EMA phase lag.

    #align(center)[
      #table(
        columns: (1.2fr, 1.8fr, 0.9fr, 1.0fr, 0.8fr, 0.9fr),
        inset: (x: 4pt, y: 3.0pt),
        align: (left, left, center, center, center, center),
        stroke: (x, y) => if y == 0 { (bottom: 1.5pt + rgb("#1f4e79")) } else { (bottom: 0.4pt + luma(200)) },
        fill: (x, y) => if y == 0 { rgb("#eaf1f7") } else if y == 3 or y == 4 or y == 8 or y == 9 { rgb("#eefbf0") } else { none },
        [*Farm (600 steps)*], [*Controller (Offline Sim)*], [*Time*], [*Power (kW)*], [*Gain*], [*Chatter*],
        [Penmanshiel], [Unsteered (0°)], [—], [8,404.6], [0.00%], [0.00°/st],
        [(14 × MM82,], [Greedy Opt], [394 ms], [8,662.7], [+3.07%], [7.64°/st],
        [574/600 wakes)], [21-pt Smooth Risk MPC], [7.94 s], [8,645.5], [+2.87%], [*1.52°/st*],
        [], [*Fourier Policy Raw*], [*1.32 ms*], [*8,667.2*], [*+3.13%*], [4.50°/st],
        [], [*Trajectory Policy PINN*], [0.84 ms/st], [8,627.9], [*+2.66%*], [1.58°/st],
        [Kelmarsh], [Unsteered (0°)], [—], [7,092.4], [0.00%], [0.00°/st],
        [(6 × MM92 3D,], [Greedy Opt], [395 ms], [7,329.8], [+3.35%], [5.48°/st],
        [600/600 wakes)], [21-pt Smooth Risk MPC], [7.63 s], [7,321.0], [+3.22%], [*1.20°/st*],
        [], [*Fourier Policy Raw*], [*1.34 ms*], [*7,326.3*], [*+3.30%*], [3.13°/st],
        [], [*Trajectory Policy PINN*], [0.85 ms/st], [7,291.3], [*+2.81%*], [1.46°/st],
      )
    ]

    #figure(
      image("figs/fig6_m3_controller_pareto.png", height: 7.8cm, width: 100%, fit: "contain"),
      caption: [Closed-loop gain vs. yaw chatter Pareto and 210×–6,014× inference speedup (`Offline Sim, Test >= 2022`).],
    )
  ]

  #pop.column-box(heading: "6. Key Findings & Epistemic Scope")[
    1. *Near-Noise-Floor Power Modeling:* Adding `era5_gust10`, `era5_shear`, `era5_veer`, and physics-conditioned `sig_net` yields 2.2%–2.8% rated RMSE (30.8–39.2 kW MAE) with calibrated uncertainty on 2.15M unseen test rows.
    2. *Solving Operational NWP Collapse:* Horizon-specific NWP gating + NWP–SCADA discrepancy trained on 2017–2021 archived forecasts cuts 6h power RMSE by 47.8% (Penmanshiel) and 47.9% (Kelmarsh) vs. persistence while preserving 10m accuracy.
    3. *Real-Time Smooth Control:* `TrajectoryPolicyPINN` beats post-hoc EMA filtering on both power (+2.66%..+2.81%) and smoothness (1.46°–1.58°/step) in $< 1"ms"$ per control tick, while `FourierPolicyPINN` matches online 21-pt Risk MPC gains (+3.13%..+3.30%) $approx 6,000times$ faster.
    4. *Epistemic Boundary:* Models 1 & 2 are verified on held-out 2022–2024 SCADA and real archived NWP; Model 3 wake physics are calibrated on real SMARTEOLE field steering data, and farm-wide closed-loop benchmarks are *offline simulations*.
  ]

])

#pop.bottom-box()[
  *Wind Farm Control PINN* — PAAI Poster | Reproducible Pipeline: Penmanshiel (14× MM82) + Kelmarsh (6× MM92) + SMARTEOLE (7× MM82)
]