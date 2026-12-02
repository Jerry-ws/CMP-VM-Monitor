# CMP-VM-Monitor — Virtual Metrology and Metrology Sampling for CMP

[中文](README.md)

Metrology is a bottleneck in a wafer fab, and not every wafer can be measured. Virtual metrology (VM) predicts each wafer from tool sensor data, but it drifts as consumables wear and after they are replaced. Engineers also cannot easily tell when to trust it or which wafers to send to real metrology.

This project uses real CMP data from PHM 2016 to compare three kinds of VM model under a **limited metrology budget with delayed measurement results**:

- LightGBM with EWMA bias correction (the original version)
- the tabular foundation model TabPFN v2
- the online Gaussian process published by NIST in 2025, which I implemented from the paper because the authors' code is not public

Each model outputs an MRR prediction and a 90% prediction interval.

**Highlights**

- Built a time-ordered virtual metrology pipeline on real CMP data with a 10% measurement budget, a 10-wafer result delay and consumable changes.
- Reached an RMSE of 4.97 with TabPFN v2, down from 8.20 with no metrology and close to the 4.57 of measuring every wafer (89% of the possible gain). Outperformed LightGBM (5.29) and my reimplementation of a 2025 NIST Gaussian process method (6.66).
- Added 90% prediction intervals that widen with time since the last measurement and after dresser or head changes, showing when a prediction can be trusted. Coverage stayed at about 93% right after maintenance, versus 84% when the intervals did not widen. Cut false alarms from 43 to 15 with the LightGBM version, compared with measuring wafers after each maintenance.

## Key results

10% metrology budget, measurements returned 10 wafers later, mean over 5 starting points:

| Method | RMSE (all) | RMSE (≤ 20 wafers after maintenance) | Actual coverage of the 90% interval |
|---|---|---|---|
| No metrology, VM only | 8.20 | 8.32 | – |
| NIST OGP-style, variance sampling | 7.24 | 8.71 | 90.1% |
| NIST OGP-style, fixed sampling | 6.66 | 8.24 | 88.3% |
| NIST OGP-style, fixed sampling + the same EWMA | 6.21 | 6.62 | 89.1% |
| Measure after maintenance (rule) | 5.75 | 5.66 | 90.7% |
| **LightGBM + EWMA (original version)** | **5.29** | 5.84 | 91.8% |
| **TabPFN v2 + EWMA** | **4.97** | **5.17** | 92.0% |
| Reference: measure every wafer (LightGBM, same 10-wafer delay) | 4.57 | 4.12 | 89.7% |

![Test results](docs/img/test_results_en.png)

- With 10% of wafers measured, TabPFN recovers 89% of the RMSE improvement of measuring every wafer, (8.20 − 4.97) ÷ (8.20 − 4.57). LightGBM recovers 80%, (8.20 − 5.29) ÷ (8.20 − 4.57).
- Coverage is the share of actual values that fall inside the 90% prediction interval. It should be close to 90%; well below 90% means the interval is too narrow and overconfident.
- Against the measure-after-maintenance rule, RMSE is 8% lower (p = 0.017) and false alarms fall from 43 to 15. At a 5% budget the gap is larger: 8 false alarms against 104.
- TabPFN v2 is significantly better than LightGBM at 3–10% budgets (6–13% lower RMSE). At 20% and 1% no significant difference was observed.
- NIST OGP-style is significantly worse at every budget (p < 0.001). Even with the same EWMA bias correction, its RMSE is 0.93 higher than the original LightGBM version's.

## System overview

```mermaid
flowchart TD
    A["PHM 2016 CMP data<br/>2,821 wafers, 75 features, 3 chamber groups"] --> B["<b>Time-ordered replay</b><br/>only returned measurements are used"]
    B --> C["<b>VM model</b><br/>LightGBM + EWMA<br/>TabPFN v2 (dynamic context)<br/>NIST OGP-style (external baseline)"]
    C --> D["<b>MRR prediction</b><br/>+ 90% prediction interval"]
    D --> E{"<b>Measure?</b><br/>fixed sampling<br/>or uncertainty-based"}
    E -- yes --> F["Metrology<br/>result after 10 wafers"]
    F -. true value .-> C
    D --> G["Evaluation and dashboard<br/>RMSE, coverage, false alarms, inference time"]
```

## Data and experimental protocol

**Data**: the PHM Society 2016 Data Challenge CMP data set. It is the real sensor record of one polisher, with a material removal rate (MRR) measurement for every wafer. It includes the training set plus the test and validation answers released by the organisers.

- 2,821 wafers remain after removing 4 corrupt labels (> 4000) and 4 runs with broken timestamps.
- Three chamber groups are handled separately: chambers 1–3 stage A (MRR ≈ 151), chambers 4–6 stage A (≈ 73) and stage B (≈ 80).
- Each wafer's sensor signals become 75 features. These are statistics of pressures, rotation speeds and slurry flow, plus consumable usage and wafers since the last consumable change.
- Consumable changes (dresser, head membrane, polishing pad) are detected from resets of the usage counters.
- The official download links no longer work, so `src/download.py` downloads the files from the Wayback Machine and checks that they are complete. The data belongs to the organisers and is not included in this repo.

**Time-ordered replay**:

- Wafers are sorted by processing time. The first part is treated as history in which every wafer was measured, and is used to train the models. The rest is simulated one wafer at a time, as if the model were running on the line.
- I tried 5 split points between history and simulation (the first 20%, 22.5%, 25%, 27.5% and 30%) to check that the results do not depend on one lucky starting point.
- A wafer sent to metrology reports its true value 10 wafers later. This delay is an experimental assumption, not a record from a real metrology station.
- The model never sees the true value of an unmeasured wafer; it is used only for scoring afterwards.
- `tests/test_no_leak.py` checks that at every step the model can only use measurements that have already come back. It covers delays of 0, 10 and 30 wafers.
- The data has no spec limits, so I estimated them from the history: each group's median plus and minus 3 robust standard deviations (a spread measure that a few extreme values cannot inflate). A false alarm is a wafer whose VM prediction is outside this range while its actual value is inside.

**Statistical tests**:
- Two methods at the same budget are compared with a paired block bootstrap: blocks of 50 wafers, the same blocks resampled for both methods, 2,000 resamples.
- Sampling policies and ablations use paired t-tests over the 5 starting points.

## Method

**VM model (LightGBM)**: the base prediction $`f(x_t)`$ is the average of 3 LightGBM models, retrained every 200 wafers on the measurements returned so far.

**EWMA bias correction**: each chamber group $`g`$ tracks its own bias $`b_g`$. When the measurement $`y_j`$ of wafer $`j`$ comes back:

```math
b_g \leftarrow (1-\lambda)\,b_g + \lambda\,\bigl(y_j - f(x_j)\bigr), \qquad \lambda = 0.3
```

```math
\hat y_t = f(x_t) + b_g
```

In plain terms, the new bias is 70% of the old bias plus 30% of the latest measured error, and it is added to every following prediction. Without this step RMSE rises from 5.29 to 6.56. It is the main source of the LightGBM version's gain.

**90% prediction interval**: the width adjusts automatically; nobody sets it by hand. It follows the uncertainty of the bias, $`P_g`$, and adaptive conformal prediction corrects the actual coverage.

- Each wafer adds $`q`$ to the bias uncertainty, and a dresser or head change adds $`J`$ more.
- When a measurement comes back, the uncertainty shrinks with a Kalman gain:

```math
K = \frac{P_g}{P_g + R_t}, \qquad P_g \leftarrow (1-K)\,P_g
```

- The prediction scale is

```math
\sigma_t = \sqrt{P_g + R_t}, \qquad R_t = \sigma_n^2 + s_t^2
```

  where $`s_t`$ is the standard deviation of the 3 models' predictions. $`q`$, $`J`$ and the noise variance $`\sigma_n^2`$ are estimated from the variogram of the history residuals.
- The half-width is the $`(1-\alpha_t)`$ quantile of the group's last 60 standardised residuals $`|y_j-\hat y_j|/\sigma_j`$:

```math
h_t = Q_{1-\alpha_t}\!\left(\left\{\tfrac{|y_j-\hat y_j|}{\sigma_j}\right\}\right)\cdot \sigma_t
```

- Each returned wafer adjusts $`\alpha_t`$ depending on whether it fell inside its interval (target $`\alpha = 0.1`$, step $`\gamma = 0.01`$):

```math
\alpha_t \leftarrow \mathrm{clip}\Bigl(\alpha_t + \gamma\,\bigl(\alpha - \mathbf 1[\,|y_j-\hat y_j| > h_j\,]\bigr),\ 0.01,\ 0.5\Bigr)
```

**TabPFN v2 with a dynamic context**: TabPFN does not update its weights. Instead, the returned measurements go into its context:

```math
\hat y_t = f_{\mathrm{TabPFN}}(x_t \mid \mathcal C_t) + b_g
```

```math
\mathcal C_t = \mathcal H \cup \{(x_j, y_j) : j \in \mathcal M,\ j + 10 \le t\}
```

Here $`\mathcal H`$ is the history and $`\mathcal M`$ the set of wafers sent to metrology. The context is rebuilt every 20 wafers. Everything else (EWMA, prediction interval, sampling) is the same as in the LightGBM version.

**Sampling**: each chamber group measures one wafer every fixed number of wafers, so a 10% budget means one in 10.

## Model comparison: TabPFN v2

| Metrology budget | 20% | 10% | 5% | 3% | 1% |
|---|---|---|---|---|---|
| LightGBM + EWMA (original version) | 4.97 | 5.29 | 5.56 | 6.30 | 6.57 |
| TabPFN v2 + EWMA | 4.92 | **4.97** | **5.16** | **5.51** | 6.81 |
| Difference | no significant difference observed | **−6%** | **−7%** | **−13%** | no significant difference observed |

- TabPFN has a clear advantage at 3–10% budgets. At 1% it is slightly worse, though not significantly. Interval coverage stays above 90% at every budget.
- The version that picks its context by tool state is best right after maintenance. With only 1 new measurement after each maintenance, its post-maintenance RMSE is 4.85 against 5.51 for LightGBM (p = 0.003).
- No significant difference was observed between TabPFN at 5% and LightGBM at 10% (5.16 vs 5.29, p = 0.22). This is not a proof of equivalence, and TabPFN's interval is wider (23.5 vs 19.8).
- Inference time: TabPFN takes about 75 ms per wafer and needs a GPU (RTX 4060 laptop, under 1 GB of VRAM). LightGBM takes about 7 ms.

<details>
<summary>Full TabPFN results (three context designs)</summary>

| Budget | Version | RMSE | RMSE after maint. | Coverage (all / after maint.) | Difference from LightGBM [95% CI] | p |
|---|---|---|---|---|---|---|
| 20% | all returned measurements | 4.92 | 4.97 | 0.900 / 0.930 | −0.05 [−0.20, +0.10] | 0.57 |
| | recent measurements only | 5.35 | 6.24 | 0.905 / 0.900 | +0.38 [+0.12, +0.67] | 0.001 |
| | picked by tool state | 5.14 | 4.90 | 0.899 / 0.919 | +0.17 [−0.01, +0.34] | 0.058 |
| 10% | all returned measurements | **4.97** | **5.17** | 0.920 / 0.933 | **−0.31 [−0.50, −0.12]** | < 0.001 |
| | recent measurements only | 5.61 | 6.71 | 0.924 / 0.909 | +0.32 [−0.03, +0.70] | 0.086 |
| | picked by tool state | 5.19 | 5.31 | 0.914 / 0.924 | −0.09 [−0.27, +0.09] | 0.34 |
| 5% | all returned measurements | **5.16** | 5.52 | 0.937 / 0.961 | **−0.40 [−0.65, −0.15]** | 0.001 |
| | recent measurements only | 5.94 | 7.51 | 0.934 / 0.915 | +0.39 [+0.04, +0.74] | 0.029 |
| | picked by tool state | 5.33 | 5.47 | 0.935 / 0.959 | −0.23 [−0.47, +0.01] | 0.058 |
| 3% | all returned measurements | **5.51** | 5.91 | 0.953 / 0.970 | **−0.80 [−1.09, −0.50]** | < 0.001 |
| | recent measurements only | 6.55 | 8.24 | 0.940 / 0.922 | +0.25 [−0.18, +0.68] | 0.27 |
| | picked by tool state | **5.50** | **5.71** | 0.949 / 0.965 | **−0.81 [−1.08, −0.50]** | < 0.001 |
| 1% | all returned measurements | 6.81 | 6.52 | 0.964 / 0.991 | +0.23 [−0.15, +0.64] | 0.26 |
| | recent measurements only | 8.33 | 9.29 | 0.946 / 0.957 | +1.76 [+1.29, +2.21] | < 0.001 |
| | picked by tool state | 6.35 | **5.88** | 0.970 / 0.985 | −0.23 [−0.56, +0.14] | 0.23 |

"Picked by tool state" means 200 wafers from the same chamber group. They always include the group's 30 latest measurements, and the rest are the wafers closest in consumable usage and wafers since maintenance. Raw data: `results/tabpfn_*.csv`.
</details>

## External baseline: NIST OGP-style

Han et al. (IEEE TSM 2025) proposed an online Gaussian process (OGP) VM on the same PHM 2016 data, with dynamic sampling driven by the predictive variance. The authors' code is not released, so I implemented it from the paper text. It runs in the same replay, with the same 10-wafer delay and the same 5 starting points. This is an OGP-style implementation, not a full reproduction.

| Metrology budget | 20% | 10% | 5% | 3% | 1% |
|---|---|---|---|---|---|
| LightGBM + EWMA (original version) | **4.97** | **5.29** | **5.56** | **6.30** | **6.57** |
| OGP, fixed sampling | 6.39 | 6.66 | 7.39 | 7.97 | 9.33 |
| OGP, fixed sampling + EWMA | – | 6.21 | – | – | – |
| OGP, variance sampling (measured share matched to budget) | 7.05 | 7.24 | 8.08 | 8.86 | 9.77 |
| OGP, paper setting t = 0.8 (actual measured share) | 8.42 (18.3%) | 8.43 (9.5%) | 8.93 (4.9%) | 8.87 (3.2%) | 9.54 (1.4%) |

- **Every version is significantly worse at every budget** (p < 0.001). The EWMA version was run at 10% only.
- **GP check on the official split**: on the official split, with plenty of labels and no delay, the GP is comparable to LightGBM (MSE 8.8–10.1 vs 8.8–9.7). The gap is therefore not caused by a weak GP implementation. A likely reason is that, with few and delayed labels, the GP adapts poorly to changes after maintenance: its post-maintenance RMSE is 8–10.5, against 5–7 for the original LightGBM version.
- **Sampling selection bias**: wafers chosen by variance are mostly atypical (RMSE 8.61 on them against 7.08 on unmeasured wafers). Updating the model on them may lower overall accuracy, and stretches of up to 411 wafers go unmeasured. This is a likely explanation, not a causal proof.
- The GP's own 90% interval covers only 75–84% overall and 61–77% after maintenance. With this project's adaptive conformal step it rises to 86–91%.
- A Matern kernel showed no significant difference (p = 0.20), and a single GP shared by all groups was worse, so one GP per group is kept.

<details>
<summary>Differences from the paper</summary>

| Item | Paper | This project |
|---|---|---|
| Input features | the important features listed in Table I (full list could not be confirmed) | consumable usage, wafers since consumable change, the 10 features most correlated with MRR in the history, and the latest measurement of the same group |
| Kernel | SE, single length scale | one length scale per input (ARD) plus white noise |
| Metrology delay | none | 10 wafers |
| Hyperparameter updates | every batch or every few batches | every 200 wafers |
| Sampling threshold | t-th percentile of predictive variance, t ≈ 0.8 | the t = 0.8 version is listed separately; the main version sets the threshold so the measured share equals the budget |
| Compared with | EWMA, KF, BARX and other linear methods, two data groups | LightGBM and TabPFN, three groups, 5 budgets, 5 starting points |

The paper's conclusion holds in its own setting (no metrology delay, linear competitors). This project did not reproduce that advantage in its setting. Raw data: `results/ogp_*.csv`, `results/ogp_benchmark.json`.
</details>

## Sampling policies and ablations

<details>
<summary>Sampling policies (10% budget)</summary>

| Sampling policy | Share measured | RMSE | Coverage | False alarms |
|---|---|---|---|---|
| No metrology | 0% | 8.20 | – | – |
| **Fixed per-group sampling (original version)** | 10.0% | **5.29** | 91.8% | **15** |
| Budget allocated by drift speed | 9.8% | 5.27 | 91.2% | 17 |
| Most uncertain wafers | 10.9% | 5.32 | 91.7% | 25 |
| Random | 10.1% | 5.54 | 91.7% | 28 |
| Measure after maintenance (rule) | 8.5% | 5.75 | 90.7% | 43 |
| Measure every wafer | 100% | 4.57 | 89.7% | 19 |

At a 10% budget the rule used only 8.5%. At a 15% budget it actually used 13.3%, and its RMSE of 5.36 was still worse than the original version at 10%. At 15% and 20% no significant difference was observed between the two. Each 10 wafers of metrology delay adds about 0.4–0.5 RMSE.
</details>

<details>
<summary>Ablations (10% budget)</summary>

| Version | RMSE | Difference from original | p | Coverage (all / after maintenance) |
|---|---|---|---|---|
| Original version | 5.29 | – | – | 91.8% / 92.7% |
| No bias correction | 6.56 | +1.27 | 0.002 | 90.6% / 91.9% |
| EWMA weight 0.1 | 5.71 | +0.42 | 0.004 | |
| EWMA weight 0.5 | 5.24 | −0.05 | 0.10 | |
| Kalman filter instead of EWMA | 5.34 | +0.05 | 0.39 | |
| Budget allocated by drift speed | 5.27 | −0.02 | 0.73 | |
| Interval does not widen with time or maintenance | 5.29 | 0 | – | 88.5% / **83.8%** |

If the interval does not widen with time since the last measurement or after maintenance, coverage right after maintenance falls to 84%. Raw data: `results/main.csv`, `results/ablation.csv`, `results/delay.csv`.
</details>

## Research findings and negative results

These attempts did not improve results, but they explain the choices made:

- **Adaptive sampling and reinforcement learning**:
  - Dynamic programming gives the best measurement times in hindsight (`src/headroom.py`). Even knowing in advance when drift happens, that schedule is only 11–23% better than fixed sampling at a 10% budget.
  - None of the runnable policies captured that gap (about 0% gain): allocation by drift speed, a Kalman filter, the most-uncertain-wafer policy and a Lagrangian look-ahead (`src/lookahead.py`).
  - With the current features, the experiments do not show enough benefit to justify reinforcement learning. Signals that show drift early, such as FDC features, are more likely to help.
- **Choosing the most uncertain wafers** causes sampling selection bias and pulls the bias correction off. It appeared both in this project's own version and in NIST OGP's variance sampling.
- **TabPFN with recent measurements only**: dropping the history made results worse at almost every budget.
- **TabPFN with EWMA corrects the same bias twice**: EWMA is essential for LightGBM but does not help TabPFN, because the context already holds the latest measurements. For the recent-only and tool-state versions, removing EWMA was even slightly better (p ≈ 0.04–0.06).
- **Random splits are optimistic**: on the official split LightGBM reaches MSE 9.73 (RMSE 3.12). In the time-ordered replay, even measuring every wafer gives RMSE 4.57.

## Monitoring dashboard

A Streamlit dashboard with four tabs:

- **Line monitor**: each chamber group's VM prediction, 90% prediction interval, measured wafers, consumable changes and current status
- **Policy comparison**: RMSE of each sampling policy at each budget
- **Validation**: ablations and the effect of metrology delay
- **Model comparison**: LightGBM, TabPFN and OGP side by side, with 95% confidence intervals and a summary of the findings

![Dashboard](docs/img/app.jpg)

```powershell
streamlit run app/dashboard.py
```

There is also a REST API (`uvicorn app.api:app`): `/groups`, `/groups/{group}`, `/wafers/{id}`, `/summary`.

## Limitations

- One data set and one tool. The method was designed while looking at this data.
- The test periods of the 5 starting points overlap heavily; they are not 5 independent data sets. The bootstrap assumes 50-wafer blocks are independent.
- Many tests are reported, and the p values are not corrected for multiple comparisons.
- Metrology delay is a fixed 10 wafers, with no model of the metrology queue or its cost.
- MRR was scaled by the organisers and has no physical unit; the spec limits are estimated from the history.
- There are only 15 out-of-spec episodes, mostly single wafers. That is too few for detection rates to compare methods.
- NIST OGP is implemented from the paper text. Its features and sampling threshold may differ from the authors' version.
- Everything is an offline replay; the system has not been used on a production line.

## Environment and reproduction

Python 3.12, with package versions in `requirements.txt`. The main system and OGP need only a CPU; the test machine had an i7-13620H and 16 GB of RAM.

TabPFN uses TabPFN 10.3.0 with the public v2 weights and PyTorch 2.14.1 (CUDA 12.6). It was tested on an RTX 4060 laptop GPU (8 GB).

```powershell
pip install -r requirements.txt
python src/download.py               # download the data (about 11 MB)
python src/data.py                   # raw sensor data -> one row per wafer
python src/features.py               # cleaning, groups, consumable changes
python tests/test_no_leak.py         # check the model only sees returned measurements
python src/benchmark.py              # official-split check
python src/experiment.py main        # policies x budgets x 5 starting points (about 4 min)
python src/experiment.py ablation    # ablations
python src/experiment.py delay       # metrology delay
python src/headroom.py               # hindsight upper bound
python src/lookahead.py              # Lagrangian look-ahead
python src/figures.py
python src/plot_readme.py            # README figures
```

TabPFN (`pip install -r requirements-tabpfn.txt`, about 2.5 h) and OGP (about 1.5 h):

```powershell
powershell -File scripts/run_tabpfn.ps1; python src/tabpfn_exp.py report
python src/ogp_benchmark.py; powershell -File scripts/run_ogp.ps1; python src/ogp_exp.py report
```

Main code:
- `src/stream.py`: time-ordered replay, VM, bias correction, prediction interval, sampling
- `src/tabpfn_exp.py`: TabPFN experiment
- `src/ogp_exp.py`: OGP-style baseline
- `src/headroom.py`: hindsight upper bound
- `app/`: dashboard and API

## References

- PHM Society 2016 Data Challenge: Wafer CMP. [Call for participation](https://phmsociety.org/wp-content/uploads/2016/05/PHM16DataChallengeCFP.pdf)
- Han, X., Miller, M., Moyne, J., Vogl, G. W., Penkova, A., & Jia, X. (2025). A comparative study of semiconductor virtual metrology methods and novel algorithmic framework for dynamic sampling. *IEEE Transactions on Semiconductor Manufacturing*, 38(2), 232–239. [doi:10.1109/TSM.2025.3531920](https://doi.org/10.1109/TSM.2025.3531920)
- Hollmann, N., et al. (2025). Accurate predictions on small data with a tabular foundation model. *Nature*, 637, 319–326.
- Gibbs, I., & Candès, E. (2021). Adaptive conformal inference under distribution shift. *NeurIPS 34*.
