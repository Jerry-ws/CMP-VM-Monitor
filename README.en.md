# CMP-VM-Monitor — Virtual Metrology and Metrology Sampling for CMP

[中文](README.md)

Metrology is a bottleneck in a wafer fab, so not every wafer can be measured. Virtual metrology (VM) predicts every wafer from tool sensor data, but it drifts as consumables wear and after they are replaced. Engineers also cannot tell when to trust it or which wafers to send to real metrology.

**This system** predicts each wafer's material removal rate (MRR) with VM, attaches a 90% confidence interval, and keeps correcting the VM's bias with a fixed share of measured wafers. All results come from **replaying real tool data in time order**, with metrology results arriving 10 wafers late, as on a production line.

## Method

```mermaid
flowchart TD
    A["Wafer polished<br/>sensor data"] --> B["<b>VM prediction</b><br/>LightGBM<br/>+ bias correction"]
    B --> C["<b>90% interval</b><br/>wider the longer<br/>since correction"]
    C --> D{"<b>Measure?</b><br/>fixed share<br/>per group"}
    D -- yes --> E["Metrology<br/>result after<br/>10 wafers"]
    E -. true value .-> B
```

- **VM prediction**: each wafer's sensor signals become 75 features. These are statistics of pressures, rotation speeds and slurry flow, plus consumable usage and wafers since the last consumable change. MRR is the average of 3 LightGBM models, retrained every 200 wafers on the measurements returned so far.
- **Bias correction**: each chamber group tracks its own bias. When a measurement comes back, the bias is updated with an EWMA (weight 0.3) and added to the next predictions. Most of the system's gain comes from this step.
- **90% interval**: the interval widens with the number of wafers since the last correction, and again after a dresser or head change. Adaptive conformal prediction then keeps the actual coverage near 90%.
- **Sampling**: each of the three chamber groups measures one wafer every fixed number of wafers. A 10% budget means one in 10.

The system never sees the true value of an unmeasured wafer. It is used only for scoring afterwards.

## Data

The data is the PHM Society 2016 Data Challenge CMP data set: real sensor records from one polisher, with an MRR measurement for every wafer. It includes the training set plus the test and validation answers released by the organisers.

- 2,821 wafers remain after removing 4 corrupt labels (> 4000) and 4 runs with broken timestamps.
- Three chamber groups are handled separately: chambers 1–3 stage A (MRR ≈ 151), chambers 4–6 stage A (≈ 73) and stage B (≈ 80).
- Consumable changes (dresser, head membrane, polishing pad) are taken from resets of the usage counters.
- The first 20–30% is history in which every wafer was measured; the rest is replayed in time order. The 5 seeds start at different points.

The original download links no longer work. `src/download.py` fetches the files from Wayback Machine snapshots and checks their hashes. The data is not redistributed with this project.

## Results

10% metrology budget, mean of 5 seeds:

| This system vs. | VM error (RMSE) | False alarms | Interval coverage |
|---|---|---|---|
| No metrology (VM only) | **5.29 vs 8.20** | – | 91.8% |
| Measure-after-maintenance rule | **5.29 vs 5.75** (8% lower, p = 0.017) | **15 vs 43** | 91.8% vs 90.7% |
| Measure every wafer | 5.29 vs 4.57 | 15 vs 19 | 91.8% vs 89.7% |

![Test results](docs/img/test_results_en.png)

The grey lines on the left are the other sampling policies:
- measure after maintenance: fixed sampling plus 5 wafers after each consumable change
- random sampling
- the wafers the model is least sure about

- Measuring 10% gives 80% of the benefit of measuring every wafer: (8.20 − 5.29) ÷ (8.20 − 4.57).
- At a 5% budget the rule raises 104 false alarms against 8 for this system, and this system's RMSE is 15% lower (p = 0.011). At 15% and 20% there is no significant difference.
- The rule loses because it spends its budget on the few wafers after maintenance and leaves less for routine correction. At a 10% budget it used only 8.5%, but even when it used 13.3% its RMSE (5.36) was still worse.
- Bias correction is the key step: without it RMSE rises from 5.29 to 6.56. If the interval does not widen with time since the last correction, coverage right after maintenance falls to 84%.
- Each 10 wafers of metrology delay adds about 0.4–0.5 RMSE.

<details>
<summary>All sampling policies (10% budget) and ablations</summary>

| Sampling policy | Share measured | RMSE | Coverage | False alarms |
|---|---|---|---|---|
| No metrology | 0% | 8.20 | – | – |
| **Fixed per-group sampling (this system)** | 10.0% | **5.29** | 91.8% | **15** |
| Budget allocated by drift speed | 9.8% | 5.27 | 91.2% | 17 |
| Most uncertain wafers | 10.9% | 5.32 | 91.7% | 25 |
| Random | 10.1% | 5.54 | 91.7% | 28 |
| Measure after maintenance (rule) | 8.5% | 5.75 | 90.7% | 43 |
| Measure every wafer | 100% | 4.57 | 89.7% | 19 |

| Ablation (10% budget) | RMSE | vs. system | p | Coverage (all / after maintenance) |
|---|---|---|---|---|
| This system | 5.29 | – | – | 91.8% / 92.7% |
| No bias correction | 6.56 | +1.27 | 0.002 | 90.6% / 91.9% |
| EWMA weight 0.1 | 5.71 | +0.42 | 0.004 | |
| EWMA weight 0.5 | 5.24 | −0.05 | 0.10 | |
| Kalman filter instead of EWMA | 5.34 | +0.05 | 0.39 | |
| Budget allocated by drift speed | 5.27 | −0.02 | 0.73 | |
| Fixed-width interval | 5.29 | 0 | – | 88.5% / **83.8%** |

p values come from paired t-tests over 5 seeds. Raw data: `results/main.csv`, `results/ablation.csv`, `results/delay.csv`.
</details>

### Would smarter sampling, such as reinforcement learning, help?

First compute the upper bound. Dynamic programming finds the best measurement times in hindsight, which are then compared with fixed sampling (`src/headroom.py`):

- Even knowing in advance when drift happens, the best schedule is only 11–23% better than fixed sampling at a 10% budget.
- None of the policies that can actually run captured any of that gap: allocation by drift speed, a Kalman filter, the most-uncertain-wafer policy and a Lagrangian look-ahead (`src/lookahead.py`). All stayed at about 0%.
- So **reinforcement learning is not worth doing on this data**. The available signals do not predict when drift happens. The next step should be a signal that shows drift early, such as FDC features.

### Swapping the model: TabPFN v2 (tabular foundation model)

LightGBM is replaced by TabPFN v2 (public weights) and everything else is kept the same. TabPFN needs no training: every 20 wafers the returned measurements become its new context. On an RTX 4060 laptop GPU it uses less than 1 GB of VRAM.

| Metrology budget | 20% | 10% | 5% | 3% | 1% |
|---|---|---|---|---|---|
| LightGBM (this system) | 4.97 | 5.29 | 5.56 | 6.30 | 6.57 |
| TabPFN v2 | 4.92 | **4.97** | **5.16** | **5.51** | 6.81 |
| Difference | tie | **−6%** | **−7%** | **−13%** | tie |

- The fewer wafers are measured, the more TabPFN wins. At 20% and 1% there is no significant difference. Interval coverage stays above 90%.
- Giving TabPFN only recent measurements (dropping history) is worse at almost every budget. Picking the context by tool state works best right after maintenance.
- EWMA correction is essential for LightGBM but does not help TabPFN, whose context already holds the latest measurements and so tracks drift by itself.
- Cost: about 75 ms per wafer and a GPU, against about 7 ms for LightGBM.

<details>
<summary>Full TabPFN results</summary>

| Budget | Version | RMSE | RMSE after maintenance | Coverage (all / after maint.) | vs. LightGBM [95% CI] | p |
|---|---|---|---|---|---|---|
| 20% | TabPFN, all measurements | 4.92 | 4.97 | 0.900 / 0.930 | −0.05 [−0.20, +0.10] | 0.57 |
| | TabPFN, recent only | 5.35 | 6.24 | 0.905 / 0.900 | +0.38 [+0.12, +0.67] | 0.001 |
| | TabPFN, by tool state | 5.14 | 4.90 | 0.899 / 0.919 | +0.17 [−0.01, +0.34] | 0.058 |
| 10% | TabPFN, all measurements | **4.97** | **5.17** | 0.920 / 0.933 | **−0.31 [−0.50, −0.12]** | < 0.001 |
| | TabPFN, recent only | 5.61 | 6.71 | 0.924 / 0.909 | +0.32 [−0.03, +0.70] | 0.086 |
| | TabPFN, by tool state | 5.19 | 5.31 | 0.914 / 0.924 | −0.09 [−0.27, +0.09] | 0.34 |
| 5% | TabPFN, all measurements | **5.16** | 5.52 | 0.937 / 0.961 | **−0.40 [−0.65, −0.15]** | 0.001 |
| | TabPFN, recent only | 5.94 | 7.51 | 0.934 / 0.915 | +0.39 [+0.04, +0.74] | 0.029 |
| | TabPFN, by tool state | 5.33 | 5.47 | 0.935 / 0.959 | −0.23 [−0.47, +0.01] | 0.058 |
| 3% | TabPFN, all measurements | **5.51** | 5.91 | 0.953 / 0.970 | **−0.80 [−1.09, −0.50]** | < 0.001 |
| | TabPFN, recent only | 6.55 | 8.24 | 0.940 / 0.922 | +0.25 [−0.18, +0.68] | 0.27 |
| | TabPFN, by tool state | **5.50** | **5.71** | 0.949 / 0.965 | **−0.81 [−1.08, −0.50]** | < 0.001 |
| 1% | TabPFN, all measurements | 6.81 | 6.52 | 0.964 / 0.991 | +0.23 [−0.15, +0.64] | 0.26 |
| | TabPFN, recent only | 8.33 | 9.29 | 0.946 / 0.957 | +1.76 [+1.29, +2.21] | < 0.001 |
| | TabPFN, by tool state | 6.35 | **5.88** | 0.970 / 0.985 | −0.23 [−0.56, +0.14] | 0.23 |

- "As accurate with half the metrology": TabPFN at 5% and LightGBM at 10% are statistically tied (5.16 vs 5.29, p = 0.22), but the interval is wider (23.5 vs 19.8).
- With only 1 new measurement after each maintenance, the tool-state version has a post-maintenance RMSE of 4.85 against 5.51 for LightGBM (p = 0.003). With 3 or more there is no significant difference.

p values come from a paired block bootstrap: blocks of 50 wafers, 2,000 resamples, the same blocks for both methods. Raw data: `results/tabpfn_*.csv`.
</details>

### External baseline: NIST online Gaussian process (IEEE TSM 2025)

Han et al. proposed an online Gaussian process (OGP) VM with variance-threshold sampling, using the same PHM 2016 data. The authors' code is not released. This project re-implements it from the paper text (**OGP-style**, not a full reproduction) and runs it in the same replay, with the same 10-wafer delay and the same 5 seeds.

| Metrology budget | 20% | 10% | 5% | 3% | 1% |
|---|---|---|---|---|---|
| LightGBM (this system) | **4.97** | **5.29** | **5.56** | **6.30** | **6.57** |
| OGP, fixed sampling | 6.39 | 6.66 | 7.39 | 7.97 | 9.33 |
| OGP, variance sampling | 7.05 | 7.24 | 8.08 | 8.86 | 9.77 |

- OGP loses to this system and to TabPFN at every budget (p < 0.001).
- The GP itself is not weak. On the official split, with plenty of labels and no delay, it ties LightGBM (MSE 8.8–10.1 vs 8.8–9.7). It loses in the online setting: with few, delayed measurements it cannot keep up after maintenance.
- Choosing wafers by variance makes it worse. It picks unusual wafers (RMSE 8.61 on those against 7.08 on the rest), training on them pulls the model off, and it leaves stretches of up to 411 wafers unmeasured.
- The GP's own 90% interval covers only 75–84% overall and 61–77% after maintenance.

<details>
<summary>Differences from the paper</summary>

| Item | Paper | Here |
|---|---|---|
| Inputs | Table I (contents could not be extracted from the PDF) | consumable usage, wafers since consumable change, the 10 features most correlated with MRR in the history, and the latest measurement of the same group |
| Kernel | SE, single length scale | one length scale per input (ARD) plus white noise |
| Metrology delay | none | 10 wafers |
| Hyperparameter updates | every batch or every few batches | every 200 wafers |
| Sampling threshold | t-th percentile of predictive variance, t ≈ 0.8 | the paper's t = 0.8 is reported separately; the main version sets the threshold so the measured share equals the budget |
| Compared with | EWMA, KF, BARX and other linear methods, two data groups | LightGBM and TabPFN, three groups, 5 budgets, 5 seeds |

The paper's conclusion holds in its own setting (no delay, linear competitors) but not in this one. That does not make the paper wrong. Full tables, ablations and the official-split check: `results/ogp_*.csv`, `results/ogp_benchmark.json`.
</details>

## Monitoring dashboard

A Streamlit dashboard with four tabs:

- **Line monitor**: each chamber group's VM prediction, 90% interval, measured wafers, consumable changes and current status
- **Policy comparison**: RMSE of each sampling policy at each budget
- **Validation**: ablations and the effect of metrology delay
- **Model comparison**: LightGBM, TabPFN and OGP side by side, with 95% confidence intervals and a plain-language summary

![Dashboard](docs/img/app.jpg)

```powershell
streamlit run app/dashboard.py
```

There is also a REST API (`uvicorn app.api:app`): `/groups`, `/groups/{group}`, `/wafers/{id}`, `/summary`.

## Limitations

- One data set and one tool. The method was designed while looking at this data. The 5 seeds only change the starting point and do not replace a second, independent data set.
- MRR was scaled by the organisers and has no physical unit. The data has no spec limits, so median ± 3 robust standard deviations of the history are used instead.
- Metrology delay is a fixed 10 wafers, with no model of the metrology queue or its cost.
- There are only 15 out-of-spec episodes, mostly single wafers. That is too few for detection rates to compare methods.
- Everything is an offline replay; the system has not been used on a production line.

## Reproduce

```powershell
pip install -r requirements.txt
python src/download.py               # download the data (about 11 MB)
python src/data.py                   # raw sensor data -> one row per wafer
python src/features.py               # cleaning, groups, consumable changes
python tests/test_no_leak.py         # check the VM only sees returned measurements
python src/benchmark.py              # official-split check
python src/experiment.py main        # policies x budgets x 5 seeds (about 4 min)
python src/experiment.py ablation    # ablations
python src/experiment.py delay       # metrology delay
python src/headroom.py               # hindsight upper bound
python src/lookahead.py              # Lagrangian look-ahead
python src/figures.py
python src/plot_readme.py            # README figures
```

TabPFN needs a GPU (`pip install -r requirements-tabpfn.txt`, about 2.5 h). OGP runs on CPU (about 1.5 h):

```powershell
powershell -File scripts/run_tabpfn.ps1; python src/tabpfn_exp.py report
python src/ogp_benchmark.py; powershell -File scripts/run_ogp.ps1; python src/ogp_exp.py report
```

Main code:
- `src/stream.py`: time-ordered replay, VM, bias correction, intervals, sampling
- `src/experiment.py`: experiments
- `src/headroom.py`: hindsight upper bound
- `src/tabpfn_exp.py`: TabPFN experiment
- `src/ogp_exp.py`: OGP baseline
- `app/`: dashboard and API

## Data sources

- PHM Society 2016 Data Challenge: Wafer CMP. [Call for participation](https://phmsociety.org/wp-content/uploads/2016/05/PHM16DataChallengeCFP.pdf)
- Han, X., Miller, M., Moyne, J., Vogl, G. W., Penkova, A., & Jia, X. (2025). A comparative study of semiconductor virtual metrology methods and novel algorithmic framework for dynamic sampling. *IEEE Transactions on Semiconductor Manufacturing*, 38(2), 232–239. [doi:10.1109/TSM.2025.3531920](https://doi.org/10.1109/TSM.2025.3531920)
- Hollmann, N., et al. (2025). Accurate predictions on small data with a tabular foundation model. *Nature*, 637, 319–326. (TabPFN v2)
