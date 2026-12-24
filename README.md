<div align="center">

# LosPollos · Wind Farm Control PINN

**Physics-informed deep learning for wind turbine power modeling, inflow forecasting and wake-steering control**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DDP%20%C2%B7%20autograd-EE4C2C?logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/runs%20on-Kaggle%20T4%20GPU-20BEFF?logo=kaggle&logoColor=white)
![Status](https://img.shields.io/badge/status-models%20finalized%20%C2%B7%20write--up%20in%20progress-2E7D32)

[Overview](#overview) ·
[Demo](#demo) ·
[Results](#headline-results) ·
[Architecture](#architecture) ·
[Data](#data) ·
[Quick start](#quick-start) ·
[Workflow](#daily-workflow) ·
[Repository layout](#repository-layout) ·
[Troubleshooting](#troubleshooting)

</div>

---

## Overview

In a wind farm, upstream turbines leave behind a **wake**: a region of slower, more turbulent air. Downstream turbines sitting inside a wake routinely lose **25–55 %** of their power. **Wake steering** deliberately yaws an upstream turbine a few degrees off the wind (5°–20°) so that its wake is deflected away from its neighbors. The upstream turbine gives up 1–4 % of its own output, but total farm production rises.

This project builds a complete, differentiable control stack for that idea from three coupled models, trained on **27 commercial Senvion turbines** across three sites:

| Model | Role | Output |
| :--- | :--- | :--- |
| **Model 1** — Turbine digital twin | Maps atmospheric and spatial features to power | Expected power μ and heteroscedastic uncertainty σ (kW), fully differentiable |
| **Model 2** — Inflow forecaster | Forecasts Model 1's inputs from SCADA history, ERA5 and archived operational NWP | `ws`, `wd`, `TI`, `temp` with uncertainty over **10 min – 6 h** |
| **Model 3** — Wake-steering controller | Couples Models 1 and 2 through a calibrated differentiable wake layer | Cooperative yaw angles γ ∈ [−20°, +20°]ᴺ via gradient MPC or an amortized neural policy |

> **Evidence classes.** Results in this repository are kept strictly separate:
> **(A)** verified historical results on held-out data (`Test ≥ 2022`) for Models 1 and 2;
> **(B)** offline simulation results for Model 3, whose wake physics is calibrated on real SMARTEOLE field steering data — closed-loop control cannot be tested on historical UK SCADA logs;
> **(C)** untested upgrade hypotheses.

---

## Demo

<div align="center">

![Wake steering demo](poster/figs/simulation.gif)

</div>

*Wake steering in one animation: as the upstream turbine yaws from 0° to 20° and back, its wake is deflected away from the downstream turbine. The downstream turbine recovers power, and the farm total rises at the cost of a small loss upstream.*

> **Note:** this animation is a schematic toy model (Gaussian wake with linear deflection) that illustrates the principle only. It is **not** produced by the trained models, and its numbers are not project results. See [Headline results](#headline-results) for verified figures.

---

## Headline results

All numbers are on the held-out test period (`≥ 2022`) under strict temporal splits (`≤ 2020` train / `2021` validation / `≥ 2022` test).

### Model 1 — power and uncertainty (RMSE, kW)

| Farm | Binned curve | HistGradientBoosting | PINN `v2` | PINN `v3_reg` (final) |
| :--- | :---: | :---: | :---: | :---: |
| Penmanshiel (14 × MM82) | 67.20 | 49.80 | **45.28** | 45.50 (best MAE 30.79, NLL 4.9472) |
| Kelmarsh (6 × MM92) | 74.40 | 60.10 | 59.57 | **57.81** (calibrated NLL 5.2243) |

### Model 2 — cascaded forecast with genuine archived NWP (`v5-OPT`, `REAL-NWP`)

| Farm | Wind speed RMSE, 10 min → 6 h | Power RMSE (`Pow_UT`), 10 min → 6 h |
| :--- | :---: | :---: |
| Penmanshiel | 0.796 → 1.607 m/s | 163.0 → 320.7 kW |
| Kelmarsh | 0.665 → 1.135 m/s | 161.9 → 272.0 kW |

### Model 3 — simulated farm-power gain (600 steps, offline simulation)

| Controller | Penmanshiel | Kelmarsh | Character |
| :--- | :---: | :---: | :--- |
| `FourierPolicyPINN` (raw) | +3.13 % | +3.30 % | Stateless, ~1.3 ms per 600 steps |
| `TrajectoryPolicyPINN` | +2.66 % | +2.81 % | Stateful, causal, smooth (≈1.5°/step chatter) |
| 21-point smooth risk MPC | +2.87 % | +3.22 % | Acausal upper bound, ~8 s |

---

## Architecture

```text
 SCADA 36×10-min sequence + tabular lags + ERA5 (≤ t) [+ archived NWP]
                              │
                              ▼
              ┌───────────────────────────────┐
              │  MODEL 2  ForecasterV5TCN     │──► ws ± σ, wd ± σ, TI, T   (10 min … 6 h)
              └──────────────┬────────────────┘
                             │  Gauss–Hermite quadrature over forecast uncertainty
                             ▼
              ┌───────────────────────────────┐   optimizes γ* ∈ [−20°, +20°]ᴺ
              │  MODEL 3  wake layer + policy │◄──────────────────────────────┐
              │  Super-Gaussian · TI_wake     │                               │
              └──────────────┬────────────────┘                               │ backprop /
                             │  u_eff,j(γ), TI_eff,j(γ), γ_j                  │ policy net
                             ▼                                                │
              ┌───────────────────────────────┐                               │
              │  MODEL 1  Model1PINNv3        │──► μ_P,j(γ), σ_P,j(γ) ────────┘
              │  aerodynamic prior + residual │
              └───────────────────────────────┘
```

**Model 1** combines an IEC air-density-normalized aerodynamic prior with a yaw term, a residual ResNet trunk and a physics-conditioned variance head (σ ∈ [3, 150] kW). A SmoothL1 autograd penalty enforces that power does not decrease with wind speed below the rated region.

**Model 2** is a causal dilated TCN with a wide linear autoregressive bypass, Ornstein–Uhlenbeck mean-reversion priors, horizon-specific NWP weights, and a second training stage that fine-tunes through the frozen Model 1 using Unscented (Gauss–Hermite) uncertainty propagation.

**Model 3** uses a Blondel–Cathelain Super-Gaussian near-wake, Jiménez/Bastankhah deflection, Crespo–Hernández wake turbulence and root-sum-square superposition, extended to 3-D for Kelmarsh's heterogeneous hub heights. Two controller families are provided: gradient-based MPC and amortized neural policies (`FourierPolicyPINN`, stateful `TrajectoryPolicyPINN` trained with truncated BPTT).

---

## Data

| Dataset | Source | Turbines | Hardware | Role |
| :--- | :--- | :---: | :--- | :--- |
| **Penmanshiel** (Scotland) | Zenodo `10.5281/zenodo.5946808` | 14 | Senvion MM82, 2.05 MW | Primary training and evaluation |
| **Kelmarsh** (England) | Zenodo record `16807551` | 6 | Senvion MM92, 2.05 MW | Held-out larger-rotor domain |
| **SMARTEOLE** (France) | Zenodo record `7342466` | 7 | Senvion MM82, 2.05 MW | Only dataset with real wake-steering actuation; wake-layer calibration |
| **ERA5 reanalysis** | Open-Meteo Archive | site centroids | hourly → 10-min UTC | Pressure, humidity, density, shear, veer |
| **Archived operational NWP** | Open-Meteo Historical Forecast | site centroids | hourly → 10-min UTC | Genuine forecasts for Model 2 `REAL-NWP` mode |

- Data are served to the notebook from a **public HuggingFace dataset over HTTPS**: no Kaggle dataset uploads and no API keys are needed for the data itself.
- Raw SCADA is streamed to `float32` Parquet, masked with a documented rule set (`mask_m1`) rather than deleted, and aligned to a strict 10-minute UTC grid.
- The notebook uses Kaggle's `UserSecretsClient` for an optional `HF_TOKEN`.

> **Attribution.** SMARTEOLE is distributed under CC-BY-4.0 (project `ANR-14-CE05-0034`). Verify the license and attribution requirements of every dataset before any public release of derived data or checkpoints.

---

## Repository layout

```text
lospollos.ipynb                 the notebook (code + your local outputs)
assets/demo/                    README demo animation(s)
kaggle/kernel-metadata.json     shared kernel definition (committed)
kaggle/bridge.local.json        bridge config: HF repo, session key, token (gitignored)
kaggle/output/                  pulled logs and artifacts (gitignored)
scripts/kg.py                   the sync CLI (+ bridge subcommands)
scripts/kgbridge_kernel.py      local Jupyter kernel: "Kaggle Bridge (LosPollos)"
scripts/kgbridge_transport.py   shared HF transport for kernel and worker
scripts/kg_worker_template.py   worker-cell template
scripts/kgbridge_fake.py        offline fake transport for `bridge selftest`
scripts/nbstrip_local.py        pre-commit hook: strip outputs (stdlib only)
setup.sh                        collaborator bootstrap
.vscode/tasks.json              Ctrl+Shift+B and friends (committed)
.gitignore                      keeps outputs, configs and secrets out of git
```

---

## Development setup

The project is one notebook, executed on Kaggle GPUs, edited in VS Code and kept in git by four collaborators. This repository holds the notebook plus the tooling that syncs it with the shared Kaggle kernel.

```text
                         ┌──────────────────────────────┐
   edit cells locally    │  lospollos.ipynb (git)       │
                         └──────────────┬───────────────┘
              kg run (Ctrl+Shift+B)     │ push (stripped + housekeeping cell)
                                        ▼
                         ┌──────────────────────────────┐
                         │  Kaggle kernel:              │
                         │  tarikhastor/lospollos       │
                         │  GPU T4 · internet enabled   │
                         └──────────────┬───────────────┘
                     run completes      │ pull (outputs merged back inline)
                                        ▼
                         ┌──────────────────────────────┐
                         │  results visible in VS Code  │
                         │  commit = code only          │
                         └──────────────────────────────┘
```

- **Git never contains notebook outputs.** A pre-commit hook strips them, so the notebook diffs cleanly between collaborators.
- **Everyone runs their own copies of the runs**, but against the same shared kernel. See [Team etiquette](#team-etiquette).
- This repository is synchronized with [PINN-PowerSystems](https://github.com/aljaljak2/PINN-PowerSystems).

## Quick start

### 1. Prerequisites

- `git`
- `python3` (3.10+) and `pip`
- VS Code / Code OSS with the **Python** and **Jupyter** extensions (open the repo once and accept the "install recommended extensions" prompt, or see `.vscode/extensions.json`)

### 2. Clone and bootstrap

```bash
git clone git@github.com:lilhast1/LosPollosWind.git
cd LosPollosWind
./setup.sh
```

`setup.sh` installs the `kaggle` Python module and `pre-commit`, enables the git hook that strips notebook outputs, and verifies that you can reach the kernel.

If `pip` refuses to install (PEP 668 "externally managed environment"):

```bash
python3 -m pip install --user --break-system-packages "kaggle>=2.2.5"
# or, with uv:  uv tool install pre-commit && uv pip install --system "kaggle>=2.2.5"
```

### 3. Kaggle credentials

1. Log in at <https://www.kaggle.com>.
2. Avatar → **Settings** → **API** → **Create New Token**.
3. Save the downloaded `kaggle.json` to `~/.kaggle/kaggle.json` and lock it down:

```bash
mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
```

The newer token style (`~/.kaggle/access_token` + `credentials.json`) also works. **Never commit credentials.**

### 4. Get access to the shared kernel

The kernel owner adds every collaborator manually:

> <https://www.kaggle.com/code/tarikhastor/lospollos> → **⋮ menu** → **Sharing** → add each collaborator's Kaggle username.

Verify access:

```bash
python3 scripts/kg.py status     # prints: ... has status COMPLETE/RUNNING/...
```

### 5. Optional: local quick-test interpreter

For cheap edits you can run single cells locally before spending GPU minutes. VS Code is preconfigured to use the repo-local venv `windfarms/bin/python3` as the notebook interpreter; select it in the kernel picker, or use any Python with the packages you need. The notebook targets Kaggle paths (`/kaggle/working/...`) and `UserSecretsClient`, so most cells **only run correctly on Kaggle**.

---

## Daily workflow

### The main loop

| Step | Action |
| :--- | :--- |
| 1. Edit | Open `lospollos.ipynb` and write cells. Local execution is optional and only for quick sanity checks. |
| 2. Sync check | `Ctrl+Shift+B` does this automatically; as a courtesy, run the **Kaggle: Sync Check** task first. |
| 3. Push and run | **`Ctrl+Shift+B`** (task *Kaggle: Push & Run & Pull*) pushes the notebook, runs it on the T4, waits, and merges all cell outputs back inline. |
| 4. Review | Reload the notebook in VS Code: tables, plots and prints appear inline. Artifacts land in `kaggle/output/`. |
| 5. Commit | `git add lospollos.ipynb && git commit`. The hook strips outputs, so only code is committed. |

Equivalent terminal commands (full list: `python3 scripts/kg.py --help`):

```bash
python3 scripts/kg.py run        # push → watch → pull (the whole loop)
python3 scripts/kg.py push       # just push and start the run
python3 scripts/kg.py watch      # follow an already-started run
python3 scripts/kg.py pull       # fetch results of the last run and merge outputs
python3 scripts/kg.py status     # current run status
python3 scripts/kg.py logs       # print the run log
python3 scripts/kg.py sync       # compare local notebook with kernel source
```

Useful variants:

```bash
kg push --no-run                 # save a version without executing ("Quick Save")
kg push --acc NvidiaTeslaP100    # override the accelerator for one push
kg run --force                   # push even though the kernel source drifted
```

> **Note:** the first `pull` after a run completes may need a short delay while Kaggle finalizes artifacts.

### Interactive bridge: execute one cell at a time on Kaggle

`kg run` is headless and stateless: every push re-executes the whole notebook. For real development, the **bridge** gives VS Code a kernel called **Kaggle Bridge (LosPollos)** that actually lives on Kaggle, so you can edit one cell and run just that cell, with variables persisting between cells.

**One-time setup**

```bash
python3 scripts/kg.py bridge init       # asks for an HF token, creates a private HF dataset repo
python3 scripts/kg.py bridge install    # registers the local kernel (already done by setup.sh)
python3 scripts/kg.py bridge selftest   # optional offline end-to-end check
```

`bridge init` needs a Hugging Face token (<https://huggingface.co/settings/tokens>, "read" is enough) because cells and results are queued through a **private** HF dataset repo. The same token must exist as a Kaggle secret named `HF_TOKEN` (Add-ons → Secrets).

**Every work session**

```bash
python3 scripts/kg.py bridge start      # pushes and starts the worker (CPU; idle-exits after 30 min)
python3 scripts/kg.py bridge status     # check the heartbeat
python3 scripts/kg.py bridge stop       # when done: frees the Kaggle session
```

Then, in VS Code, choose **Kaggle Bridge (LosPollos)** in the kernel picker and press Shift+Enter to run cells on Kaggle with inline outputs.

**How it works.** A worker loop inside a Kaggle kernel polls the private HF repo for queued cells, executes them in the live namespace (magics, `display()`, last-expression results and tracebacks included) and writes outputs back. Heartbeats keep the session alive and let the local kernel detect a dead worker.

**Caveats**

- The bridge occupies a Kaggle session: **CPU by default**. Use `bridge start --gpu` only while training interactively.
- The worker idle-exits after 30 minutes without cells (`--idle-minutes` to change); the local kernel then asks you to restart it.
- One bridge at a time. A hung cell needs `bridge stop` followed by `bridge start`.
- ipywidgets and interrupts are not supported yet; long cells return only when finished (no mid-cell streaming).
- `bridge remote` prints worker cells to paste into a live Kaggle web editor session.

### Team etiquette

All four collaborators push to **one shared kernel**. Kaggle pushes are last-write-wins, so:

1. **Always `kg sync` before `kg push`.** It compares your notebook with what is on the kernel; `kg push` refuses to run if the kernel drifted unless you pass `--force`.
2. **Pull others' work from git, not from Kaggle.** The repository is the source of truth for code; the kernel is only the execution engine.
3. If two people genuinely need to run conflicting versions at once, coordinate, or push with `--no-run` and run one at a time.
4. Long runs are queued by Kaggle: check `kg status` before pushing if something may already be running.

### Where results live

| Location | Content | Committed? |
| :--- | :--- | :---: |
| `lospollos.ipynb` (working copy) | code + latest pulled outputs | outputs stripped on commit |
| `kaggle/output/` | run log + artifact files | no (gitignored) |
| kaggle.com/code/tarikhastor/lospollos | all versions, full logs, rendered output | on Kaggle |

---

## How the sync works

1. **Push.** `kg.py` strips all outputs, appends a hidden *housekeeping* cell (tagged `kg-housekeeping`) that copies Kaggle's own `/kaggle/working/__notebook__.ipynb` (the executed notebook *with outputs*) to `/kaggle/working/executed_lospollos.ipynb`, and pushes.
2. **Run.** Kaggle executes the notebook headless; the copy becomes a downloadable output artifact.
3. **Pull.** `kg.py` downloads the output bundle, takes `executed_lospollos.ipynb`, and merges each cell's outputs into your local notebook (matched positionally, with a source-equality check).
4. The housekeeping cell never exists in your repo copy: it is appended on push and ignored on pull, so `kg sync` stays clean.

This is how results appear inline in VS Code even though Kaggle exposes no official API for executed notebook outputs.

---

## Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `pip` errors with *externally managed environment* | `pip install --user --break-system-packages ...` or use `uv` (see setup) |
| `git push` says *Permission denied (publickey)* | Add your SSH key (`ssh-keygen` → upload to GitHub), or for this repo only: `git config --local url."https://github.com/".insteadOf "ssh://git@github.com/"` |
| pre-commit hook fails to clone a remote repo | The project uses a **local** hook on purpose; restore `.pre-commit-config.yaml` if you replaced it |
| `pull`: *no executed notebook artifact* | The run predates the tooling or the housekeeping cell failed. Check `kg logs`; results are still on kaggle.com |
| `pull`: *cell count mismatch* | The notebook changed between push and pull (two pushes interleaved). `kg sync`, take the newest code, re-run |
| `push` refuses with a drift warning | Someone pushed meanwhile: `git pull`, re-run `kg sync` to inspect; use `--force` only if you are sure |
| Run fails on Kaggle | `kg logs` (stderr is what matters), or open the kernel page → output tab |
| `kg.py` reports `No module named kaggle` after setup | Re-run `./setup.sh`; it checks for the `kaggle.api` module the tooling uses |
| Kernel status stuck at `QUEUED` | Kaggle GPU queue or weekly GPU quota exhausted (kaggle.com → profile → Settings) |
| Notebook refuses to run locally (`UserSecretsClient`, `/kaggle/working`) | Expected: the notebook targets Kaggle. Execute it there |
| Code OSS kernel picker shows no Python | Make sure the Python and Jupyter extensions are active; on Arch's `code` package, the API-proposals whitelist patch may need re-applying after an update |

---

## Contributing

1. Branch from the latest `main` and pull others' code from git before editing.
2. Edit `lospollos.ipynb`; run `kg sync` before every `kg push`.
3. Commit code only (the hook strips outputs) and open a pull request.
4. Never commit `kaggle.json`, HF tokens or `kaggle/bridge.local.json`.

## License

No license has been set for this repository yet. Add a `LICENSE` file before any public release, and check the data licenses listed under [Data](#data).

## Acknowledgements

Built on open data from the Penmanshiel and Kelmarsh wind farms (Zenodo), the SMARTEOLE wake-steering experiment, and ERA5 and operational forecast archives served through Open-Meteo.
