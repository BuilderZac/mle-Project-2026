# mle-Project-2026: Production Model Evolution & Zero-Downtime Redeployment

## Project Overview
As outlined in [`Group_Assignment_1.pdf`](Group_Assignment_1.pdf), models deployed in production degrade over time due to **concept drift**, **physics/domain shifts**, and **covariate sensor drift**. When zero downtime is tolerated, a production system must continuously monitor live SLAs and feature distributions, evolve and validate replacement candidates in the background, gate promotions with statistical rigor and latency budgets, roll out safely via canary traffic splitting, and instantaneously roll back (`regress`) on regressions.

---

## System Architecture

```mermaid
flowchart LR
    Live["Live Game Stream (4 Drift Eras)"] --> Monitor["ModelDecayMonitor (SLA + Page-Hinkley + PSI)"]
    Monitor -->|"Decay / Drift Alert (0ms Downtime)"| Evo["Async Multi-Model Evolution + Hyperparam Mutation"]
    Registry[("Versioned ModelRegistry (v1..vN)")] <-->|"Historical Champion Recall"| Evo
    Evo --> Gate["PromotionGate (Paired 95% CI + p99 Latency SLO)"]
    Gate -->|"Pass"| Shadow["Shadow Mode (Dark Launch)"]
    Shadow -->|"Healthy"| Canary["Staged Canary Rollout (50% -> 80% -> GA)"]
    Canary -->|"Guardrail Breach"| Rollback["Circuit-Breaker Rollback (regress)"]
    Canary -->|"Graduated"| Registry
    Registry -->|"Atomic Swap"| Live
```

### Key Modules
1. **[`game.py`](game.py) — Non-Stationary 2D Sidescroller with Drift Regimes (`DRIFT_ERAS`)**:
   - Infinitely scaling difficulty plus 4 distinct production drift regimes:
     - `era_1_standard`: Balanced physics and ground-spike hazard mix.
     - `era_2_overhead_surge`: *Concept Drift* — +45% low-ceiling overhead barriers & +10% scroll speed.
     - `era_3_heavy_gravity_saws`: *Physics & Hazard Drift* — +32% gravity (shorter airtime) & oscillating saws.
     - `era_4_hyper_wind_sensor_drift`: *Covariate + Speed Drift* — +28% speed, headwind, & Gaussian state sensor noise (`std=0.045`).
   - Press `E` inside the 60 FPS `tkinter` GUI to switch drift eras live, or `N` to cycle AI models.
2. **[`drift_detector.py`](drift_detector.py) — Statistical Decay & Covariate Drift Monitoring**:
   - **`PSIDriftDetector`**: Computes Population Stability Index (PSI) across state channels vs. post-deployment reference distributions to catch covariate drift proactively.
   - **`ModelDecayMonitor`**: Combines hard SLA floor checks, relative rolling-window drop (`>20%`), sequential **Page-Hinkley** downward change-point detection, and proactive PSI alerts.
3. **[`mlops_registry.py`](mlops_registry.py) — Statistical Promotion Gate, Shadow Mode, Canary, & Registry**:
   - **`PromotionGate`**: Enforces paired one-sided **95% confidence interval superiority (`CI_low > 0`)** across identical seeds, **60 FPS real-time `p99` latency SLO (`<= 0.50 ms/tick`)**, and `p10` tail-risk guardrails.
   - **`ShadowEvaluator`**: Runs challengers silently alongside production on live frames to verify `0` runtime errors and latency compliance before routing user traffic.
   - **`CanaryDeployment`**: Routes staged live traffic (`50% -> 80% -> 100% GA`) with an automatic circuit-breaker rollback if canary live scores breach guardrails.
   - **`ModelRegistry`**: Persists immutable versioned snapshots (`model_registry/v1_*.pkl` + `registry_index.json`) with parent lineage and recalls historical champions to prevent catastrophic forgetting when prior eras recur.
4. **[`models.py`](models.py) & [`baseline_model.py`](baseline_model.py) — 8 Evolvable Model Architectures + Random Floor**:
   - `RandomBaselineModel` (Floor), `EvolvableLinearModel`, `GeneticLinearModel`, `QLearningModel`, `NeuroEvolutionMLPModel`, `DecisionTreePolicyModel`, `PolicyGradientREINFORCEModel`, `KNNMemoryModel`, and `RecurrentElmanModel` — all supporting continuous, discrete, and structural hyperparameter mutation (`mutate_hyperparams`).
5. **[`harness.py`](harness.py) & [`dashboard.py`](dashboard.py) — Synchronous & Zero-Downtime Async Harnesses + HTML Dashboard**:
   - `evoHarness`: Synchronous MLOps loop compatible with `run() / evolve() / benchmark() / regress()`.
   - `ZeroDowntimeMLOpsSimulator`: Multi-threaded (`ThreadPoolExecutor`) zero-downtime pipeline serving 120+ uninterrupted live episodes (`0.00 ms` downtime) across 5 drift phases while evolving replacements in the background.
   - Auto-generates [`mlops_dashboard.html`](mlops_dashboard.html) and [`mlopsLifecycleReport.json`](mlopsLifecycleReport.json).

---

## Standalone 100-Episode Benchmark (`era_1_standard`, Seeds 1000..1099)

| Model | Paradigm | Mean Score | vs. Floor | Median | Max Score | Mean Distance | Obstacles Cleared | Train Time |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`RandomBaselineModel`** | Uniform Random Inputs | `426.19` | **FLOOR** | `280.83` | `1623.22` | `1582.8 px` | `0.91` | `0.00s` |
| **`KNNMemoryModel`** | Non-Parametric $k$-NN Memory | `542.77` | **+27.4%** | `444.12` | `2282.17` | `1915.0 px` | `1.27` | `7.19s` |
| **`PolicyGradientREINFORCEModel`** | Softmax REINFORCE Policy Gradient | `615.44` | **+44.4%** | `539.77` | `2131.27` | `2098.1 px` | `1.70` | `2.29s` |
| **`GeneticLinearModel`** | Linear Policy + Genetic Algorithm | `673.50` | **+58.0%** | `545.06` | `2538.08` | `2221.3 px` | `1.77` | `11.69s` |
| **`NeuroEvolutionMLPModel`** | 2-Layer MLP + Cross-Entropy Method | `694.86` | **+63.0%** | `556.59` | `2592.59` | `2229.3 px` | `1.68` | `28.71s` |
| **`QLearningModel`** | $n$-Step TD Q-Learning (RL) | `1295.27` | **+203.9%** | `1214.78` | `2741.39` | `3463.7 px` | `3.91` | **`0.74s`** |
| **`DecisionTreePolicyModel`** | Evolutionary Binary Decision Tree | `1343.81` | **+215.3%** | `1320.42` | `2587.96` | `3384.2 px` | `4.18` | `7.25s` |
| **`RecurrentElmanModel`** | Stateful Leaky Elman RNN | **`1368.83`** | **+221.2%** | **`1332.93`** | **`3109.42`** | **`3532.5 px`** | **`4.21`** | `29.04s` |

---

## Usage

```bash
# 1. Run the flagship Zero-Downtime Asynchronous MLOps Simulation (5 Drift Phases -> mlops_dashboard.html)
python main.py --zero-downtime --open-dashboard

# 2. Run the synchronous MLOps evolutionary harness across shifting drift eras
python main.py --evolutions 5 --candidates 4

# 3. Run the automated MLOps unit & integration test suite
python -m unittest test_mlops.py -v

# 4. Train and benchmark all 7 standalone models against the Random Baseline Floor
python trainAndCompare.py

# 5. Watch any model in the 60 FPS GUI ([N]=Next Model, [E]=Next Drift Era, [M/Tab]=Human/AI)
python game.py --watch-model rnn
python game.py --play
```
