# Chronos-2 as Model 2 (turbine input forecaster) — notes

## Environment (hasta)
* `.venv/` — Python 3.14 (system), **torch 2.14.1+cu126** (cu126 is required: the GTX 1060 is Pascal/sm_61 and newer CUDA
  wheels dropped it), chronos-forecasting 3.0.0, transformers 5.x, pandas/pyarrow/sklearn/hf-hub/matplotlib/ipykernel/requests.
  Jupyter kernel: "LosPollos Chronos (.venv)". The old `windfarms/` venv (py3.14, no torch) is untouched.
* Data: `kaggle/working/` (same layout as on Kaggle, `LPW_W` env var overrides). Downloaded from HF `B4BUK4/MPVI_project`:
  per-turbine SCADA parquets, flags, M1/M2 tables, ERA5 + archived NWP, M1 v3 / M2 v5 checkpoints, static layouts.
* **New file**: `parquet/era5/kelmarsh_nwp_hist_full_10min.parquet` — Kelmarsh archived NWP existed only for 2022+;
  fetched 2018-2024 from the Open-Meteo historical-forecast API with the exact recipe of notebook cell 43 (identical on the overlap).
  Not uploaded to HF.

## Evaluation (decisive metric = end task)
`lpw/evaluate.py` is a port of `eval_test()` from the M2 v5-OPT cells: per anchor row (turbine, cutoff) and horizon
10m/30m/1h/2h/3h/6h → ws/wd/TI/temp errors, and **Pow_UT** = RMSE of the frozen M1 v3 power when it is driven by the
forecast inputs (5-point Gauss-Hermite over the ws uncertainty) vs the measured M1-clean power at t+h.
`python -m lpw.run_baselines` reproduces the recorded M2 v5 test numbers to the decimal (sanity check of the port).
Oracle (true future inputs into M1): 50-52 kW (Penmanshiel), 62-67 kW (Kelmarsh) — the floor for any input forecaster.
Splits as the team: train ≤2020, val 2021 (model selection), test 2022-2024.

## Problems found in pokusaj2.ipynb
1. Kaggle-only (`kaggle_secrets`, `/kaggle/working`) → cannot run on hasta.
2. `vane` forecast as a weather target. It is yaw misalignment (a control action; Model 3 sets it, M1 is fed vane=0 in the M2
   evaluation) → removed.
3. Built from the M1-clean table (stops/curtailment deleted) → contexts full of holes; M2 uses the full SCADA grid. Switched.
4. K=6 nearest-neighbour clusters duplicate turbines and only see 6 turbines; Chronos-2 group attention handles a whole farm
   (70 series for Penmanshiel) cheaply → one group = one farm.
5. prediction_length 16 (2h40) cannot score the 3h/6h horizons → 36.
6. No training / evaluation code.

## What we learned
* Zero-shot Chronos-2 (no NWP) ≈ persistence; it is *worse* than persistence at 10 min (forecasts are produced in
  instance-normalised units, so precision next to the last value is poor). Plain fine-tuning without extra information
  did not move it (val 318 → 317-325).
* **Archived NWP as a known-future covariate is the lever.** ERA5 past-only covariates add ~nothing. Context 2048 vs 512 ~ same.
* Fine-tuning LR matters: 5e-5 improves for 1k steps then destroys the prior (val 264 → 295); 1e-5 improves monotonically.
* chronos-2-small (28M) ≈ chronos-2 (120M) zero-shot with NWP, and trains ~4x faster on the 1060 (120M needs 1 group per
  micro-batch to fit in 6 GB, ~2.4 s/step).
* Task-aware loss: Chronos multiplies its quantile loss by `future_target_mask`, so a float mask = loss weights
  (ws ×3, power-curve slope weighting of ws, 1/sqrt(h) horizon weighting). Optional `--pow_w`: differentiable
  forecast → frozen M1 → power smooth-L1 loss (like M2's stage 2).

## Results (TEST 2022-2024, 1500 cutoffs/farm, Pow_UT kW, mean over the 6 horizons) — `results/final_v2.csv`
| model | Penmanshiel | Kelmarsh | mean |
|---|---|---|---|
| **FT Chronos-2 (120M) + NWP ⊕ M2v5 real-NWP (blend fit on 2021)** | **266.1** | **229.3** | **247.7** |
| **FT Chronos-2-small + NWP ⊕ M2v5 real-NWP** | 266.2 | 229.3 | 247.7 |
| M2 v5 real-NWP (team) | 268.6 | 232.2 | 250.4 |
| FT Chronos-2 (120M) + NWP | 282.3 | 238.2 | 260.2 |
| FT Chronos-2-small + NWP | 282.1 | 239.5 | 260.8 |
| zero-shot Chronos-2-small + NWP | 317.7 | 260.7 | 289.2 |
| M2 v5 causal (team, no NWP) | 322.6 | 274.3 | 298.4 |
| zero-shot Chronos-2-small, no NWP | 361.8 | 302.5 | 332.1 |
| persistence | 371.2 | 315.2 | 343.2 |

* Fine-tuning: zero-shot → FT = −10 % power error (289 → 261). FT Chronos alone ties/beats M2-NWP at 10-30 min, loses at 2-6 h.
* The blend (Chronos weight ~0.6-0.8 at 10 min, →0-0.2 at 6 h for ws) is ≤ M2-NWP in all 12 farm×horizon cells (−1.1 % mean).
* 120M vs 28M: better on val (254.3 vs 257.1) but equal on test → use the small model (4x cheaper).
* Negative result: adding the differentiable power-through-M1 loss (`--pow_w 2`, init from the FT small model) made val worse
  (257 → 260-264); M1 was trained on the same years, so the loss mostly teaches Chronos M1's in-sample quirks.

Checkpoints: `kaggle/working/models/chronos_ft_small_nwp_lr1e5/best` (recommended), `chronos_ft_base_nwp_lr1e5/best`.

Caveat: the Open-Meteo "historical forecast" archive stitches the freshest model runs, so at the 3-6 h horizons it is
somewhat more accurate than a forecast that was really available at the cutoff → all NWP numbers (M2 and Chronos) are
mildly optimistic. Also: Kelmarsh M2 real-NWP was trained when Kelmarsh NWP only existed from 2022 (bfilled constant
before) — worth re-checking how that checkpoint was produced.

---------------------------------------------------------------------------------------------------------------------------
# Model 3 — forecast-driven, uncertainty-aware wake steering (`lpw/engine.py`, `lpw/m3.py`)

## Pipeline
forecast inputs (persistence / M2 / Chronos / blend) → farm free-stream inflow (inverted through the wake engine)
→ controller: every 10 min (or 1 h) choose yaw offsets (±20°) maximising E[farm power] over the next step(s), expectation by
3×5 Gauss-Hermite over the source's ws/wd error (calibrated on 2021), small penalties on |offset|² and on moves
→ simulator: wake engine (super-Gaussian + yaw deflection) → frozen M1 v3 per turbine.
Scored causally on 200 random 24 h windows per farm in 2022-2024 against the *realised* inflow, then re-scored with 4 wrong
simulators. Commands: `python -m lpw.calib_wakes`, `python -m lpw.m3_prep`, `python -m lpw.m3 --farm kelmarsh --delta 1`,
`python -m lpw.m3_smarteole --full`, `python -m lpw.m3_validate_wakes`.

## What was wrong with the team's Model 3 engine (found and fixed)
1. **Wakes ~2× too deep at both farms.** The SMARTEOLE-calibrated parameters explain the measured unsteered nacelle-speed
   pattern *worse than assuming no wakes* (skill −31 % Penmanshiel, −23 % Kelmarsh, 2022+). Re-calibrated ka/kb/eps0/depth
   + farm wd offset on ≤2020 SCADA (`calib_wakes.py`): skill +9 % / +19 % on 2022+. Penmanshiel nacelle directions carry a
   ~6.5° farm-wide offset.
2. **Yaw sign reversed.** Fed the offsets actually logged in the SMARTEOLE campaign, the engine predicted a −2.8 % pair loss
   (measured +1.3 %). Deflection sign flipped (`DEFL_SIGN`), +offset now = SMARTEOLE convention. Matters only for deployment.
3. **Steering magnitude check (only ground truth available):** SMARTEOLE pair SMV6+SMV5, logged offsets, full campaign:
   measured **+1.31 %** (bootstrap 95 % CI −0.2…+3.4 % over 195-240°), farm-calibrated engine **+1.44 %**,
   team engine +4.6 %. The team's reported 7-14 % pair gains / 2.7-3.1 % farm gains came from the over-deep wakes and a
   hand-picked 600-step "most-waked" window.
4. Free stream was taken as the farm-mean nacelle speed (already wake-reduced) → now inverted through the engine.
5. ~half of the team-style "gain" at Penmanshiel came from M1's *own* learned response to vane (gain with wakes switched off:
   +0.6 %). That is either a real static-misalignment correction or a sensor-bias artefact; it cannot be verified from passive
   data. Main results therefore use `yaw_power=cos` (M1 sees an aligned turbine, yaw costs cos^p with p from M1's prior).

## Results (TEST 2022-2024, simulated farm energy gain vs no steering, all conditions 3-25 m/s)
| decision every | info source | Penmanshiel | Kelmarsh |
|---|---|---|---|
| 10 min | oracle (true next 10 min, upper bound) | +0.86 % | +2.87 % |
| 10 min | blend (Chronos ⊕ M2) | **+0.39 %** | **+2.07 %** |
| 10 min | M2 real-NWP | +0.38 % | +2.04 % |
| 10 min | Chronos FT | +0.30 % | +2.03 % |
| 10 min | persistence (= look-up-table controller) | +0.37 % | +2.04 % |
| 1 h | oracle | +0.50 % | +2.18 % |
| 1 h | blend | **+0.15 %** | **+1.30 %** |
| 1 h | persistence | +0.13 % | +1.14 % |
| 10 min, + M1's own vane response | blend | +1.34 % | +3.23 % |

Robustness (same 10-min blend decisions re-scored): deflection ×0.5 → +0.11 % / +0.74 %; wake depth ×0.7 → +0.22 % / +1.26 %;
team SMARTEOLE params → +0.35 % / +3.51 %. Positive under every mismatch tested, but the size depends ~3× on the deflection
strength, which only SMARTEOLE constrains. Ignoring forecast uncertainty (point forecasts) gives the same nominal gain but is
less robust (Penmanshiel, deflection ×0.5: +0.02 % vs +0.11 %).

### Reading
* Simulated steering gain: ~0.4 % Penmanshiel, ~2 % Kelmarsh (Kelmarsh: 6 turbines, two rows, strong calibrated wakes).
  Literature/field AEP gains for wake steering are typically 0.5-1.5 %; Kelmarsh's +2 % is probably optimistic.
* **Forecasts barely matter at 10-min decisions** (blend +0.02-0.03 pp over persistence): the 10-min-ahead farm inflow is
  only slightly better than "now" (wd MAE 6.7° vs 7.4°) and the yaw optimum is broad. The gap to oracle (~0.5-0.8 pp) is
  the value of perfectly knowing the next 10 min, which no forecaster gets close to.
* **They matter more when setpoints are held for an hour** (fewer yaw movements): Kelmarsh blend +1.30 % vs persistence
  +1.14 % (+14 % relative), Chronos alone +1.28 %. Holding for an hour still costs ~40 % of the 10-min gain.
* 13-17 % of 10-min steps lose power vs no steering (wind shifted after the decision); yaw travel 45-85°/h farm-wide.

## Not done / limits
* **Pitch / axial-induction control: not possible with current models** — M1 has no pitch/derating input, so there is no way to
  predict the upstream turbine's power when derated. Would need a pitch-aware M1 (SCADA blade-pitch channels exist).
* All gains are simulated. The only steering ground truth (SMARTEOLE, 476 steered 10-min bins) constrains the deflection
  magnitude to roughly ±50 %; a real field test (toggle on/off) is the only way to confirm.
* Load/fatigue from yaw offsets and yaw-drive wear are not modelled (only a quadratic penalty).
