<p align="center">
  <img src="docs/assets/hero.svg" alt="Garment Productivity Analytics — CSE 463, Group G6, UCI Dataset ID 597" width="100%">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#analytics-pipeline">Pipeline</a> ·
  <a href="#1-understand-and-prepare-the-data">Data</a> ·
  <a href="#2-descriptive-analytics">Descriptive</a> ·
  <a href="#3-diagnostic-analytics">Diagnostic</a> ·
  <a href="#4-predictive-analytics">Models</a> ·
  <a href="#5-prescriptive-analytics">Recommendations</a> ·
  <a href="#how-to-run">How to run</a>
</p>

## Overview

This repository contains my **CSE 463** assignment analyzing **UCI Machine Learning Repository Dataset ID 597** (*Productivity Prediction of Garment Employees*) across the four stages of data analytics: descriptive, diagnostic, predictive, and prescriptive.

Instead of just fitting a model, the notebook walks through data quality issues, tests whether observed differences are statistically meaningful, compares four regression models across random, cross-validated, and chronological splits, and translates the evidence into practical factory actions — including honest notes on overfitting, subgroup masking, pre-shift limits, and correlation vs. causation.

### Project at a glance

| Area | Detail |
| --- | --- |
| **Course / Group / ID** | CSE 463 · Group `G6` · Student ID `233028912` |
| **Dataset** | [UCI ML Repository — ID 597](https://archive.ics.uci.edu/dataset/597) (`1,197` rows, `15` columns; `2015-01-01` to `2015-03-11`) |
| **Sample** | `800` rows, `random_state=8912` |
| **Notebook** | [`233028912_G6_GarmentOfProductivity.ipynb`](./233028912_G6_GarmentOfProductivity.ipynb) |
| **Statistical tests** | Pearson & Spearman correlation · Chi-square · Welch's t-test · Mann-Whitney U · One-Way ANOVA · Kruskal-Wallis (`α = 0.05`) |
| **Models compared** | Linear Regression · Decision Tree · Random Forest (`n_estimators=200`) · Gradient Boosting |
| **Best test result** | Gradient Boosting — Test `R² = 0.4905`, `RMSE = 0.1239`, `MAE = 0.0797` (5-fold CV `R² = 0.4598 ± 0.0828`) |

## Analytics pipeline

<p align="center">
  <img src="docs/assets/pipeline.svg" alt="Five-stage workflow from data preparation through prescriptive actions" width="100%">
</p>

```mermaid
flowchart LR
    A["UCI ID 597<br/>1,197 rows"] --> B["Sample 800 rows<br/>seed = 8912"]
    B --> C["Clean & Inspect<br/>fix typo · flag 334 WIP · check outliers"]
    C --> D["Descriptive<br/>stats · time trends · plots"]
    C --> E["Diagnostic (α = 0.05)<br/>Pearson/Spearman · Chi² · MWU / KW"]
    C --> F["Predictive (80/20, CV & Time)<br/>LR · DT · RF · Gradient Boosting"]
    D --> G["Prescriptive Actions<br/>6 evidence-based steps"]
    E --> G
    F --> G
```

## Key findings visually

<p align="center">
  <img src="docs/assets/results-summary.svg" alt="Target-met rates by key factor and 5-Fold CV vs Test R-squared comparison across four regression models" width="100%">
</p>

## 1. Understand and prepare the data

- Checked data types, missing values, duplicates (`0`), and unique category labels (`59` unique working days from `2015-01-01` to `2015-03-11`).
- Converted `date` to `datetime`, stripped whitespace, and fixed the spelling mistake in `department` (`"sweing"` → `"sewing"`).
- Found **334 missing `wip` values**, every single one in `finishing` (`sewing` has `466` rows and zero missing `wip`); created a `wip_missing` indicator and imputed `wip` with the training-set median (`1,058.5`) during modeling.
- Kept all outlier rows because they reflect real factory events, and noted:
  - `wip` reaches `21,540` (`17` IQR outliers) and `incentive` reaches `2,880` (`6` rows in `finishing`, all on `2015-03-09`, averaging `120–240` BDT per worker vs `0–119` in `sewing`).
  - `idle_time` (`14` rows, `2.0–270.0` min), `idle_men` (`14` rows, `10–45` workers), and `no_of_style_change` (`106` rows) are `0` in most rows, so every non-zero value is flagged by IQR.
  - `20` rows have `actual_productivity > 1.0` (`13` sewing, `7` finishing, max `1.1081`); kept after a sensitivity check confirmed dropping or clipping at `1.0` barely changes overall means (`0.7371` vs `0.7299` / `0.7366`) or department test significance (`p = 2.66e-07` vs `3.74e-08` / `2.85e-07`).

## 2. Descriptive analytics

- Computed summary statistics and category counts across `department` (`sewing`: `466`, `finishing`: `334`), `quarter`, `day`, and `team`.
- Overall `actual_productivity` is left-skewed (`mean = 0.7371`, `median = 0.7883`, `std = 0.1713`, `skewness = -0.8802`), with **`73.88%`** (`591 / 800`) meeting their daily target.
- `finishing` has a higher average productivity (**`0.759`**) than `sewing` (**`0.721`**), yet a lower target-met rate (**`61.68%`** vs **`82.62%`**) because finishing values swing much more widely (`std = 0.1921` vs `0.1529`).
- **Top teams:** Team 1 (`0.7958`) and Team 3 (`0.7917`), followed by Teams 2 (`0.7796`), 12 (`0.7770`), and 4 (`0.7732`). **Lowest teams:** Team 8 (`0.6793`) and Team 6 (`0.6822`), followed by Teams 7 (`0.6872`) and 5 (`0.6943`).
- Average productivity is nearly flat across days of the week (`Saturday`: `0.7568` to `Thursday`: `0.7161`), while `Quarter3` dips (`0.6973`) and weekly trends dip in mid-to-late February 2015.
- `smv` (`3.915` vs `23.544`) and `no_of_workers` (`10.234` vs `52.412`) split into two clear bimodal peaks because `finishing` and `sewing` operate very differently.

## 3. Diagnostic analytics

Every test section states its own `H0` and `H1` at `α = 0.05`.

### Correlation with `actual_productivity` (Pearson & Spearman)

| Feature | Pearson `r` | Spearman `ρ` | Spearman `p`-value | Finding |
| --- | ---: | ---: | ---: | --- |
| `targeted_productivity` | `+0.3979` | `+0.4278` | `6.075e-37` | Strongest overall positive relation |
| `no_of_style_change` | `-0.2214` | `-0.2802` | `6.750e-16` | Weak-to-moderate negative relation |
| `wip` (`n = 466`) | `+0.1277` | `+0.2452` | `8.228e-08` | Weak positive relation in sewing |
| `incentive` | `+0.0853` | `+0.2011` | `9.627e-09` | Masked overall (`r = +0.3022` without Mar 9 spikes) |
| `idle_men` | `-0.2148` | `-0.1677` | `1.836e-06` | Weak negative relation |
| `idle_time` | `-0.0663` | `-0.1676` | `1.863e-06` | Negative monotonic relation (Pearson `p = 0.061`) |
| `smv` | `-0.1422` | `-0.1591` | `6.090e-06` | Weak negative relation overall |
| `over_time` | `-0.0454` | `-0.0873` | `1.354e-02` | Very weak negative relation (Pearson `p = 0.200`) |
| `no_of_workers` | `-0.0825` | `-0.0742` | `3.595e-02` | Very weak negative relation |

- **Subgroup masking inside `sewing` vs. `finishing`:**
  - Inside **`sewing` (`n = 466`)**, `incentive` shows a **very strong positive correlation** (`r = +0.8029`, `ρ = +0.8521`, `p = 1.447e-132`), alongside `targeted_productivity` (`r = +0.6870`, `ρ = +0.7233`), `no_of_style_change` (`r = -0.2894`, `ρ = -0.3533`), and `idle_men` (`r = -0.3004`, `ρ = -0.2231`); `over_time` is not significant (`r = +0.0343`, `p = 0.460`).
  - Inside **`finishing` (`n = 334`)**, `incentive` is absent on `328` of `334` rows (`r = +0.0136`, `p = 0.804`), while larger team size (`no_of_workers`: `r = +0.2151`, `ρ = +0.3250`, `p = 1.173e-09`) and `smv` (`r = +0.2007`, `ρ = +0.1935`, `p = 3.747e-04`) relate positively to productivity.

### Categorical associations & meeting the target (Chi-square)

All minimum expected cell counts exceed `5` (lowest `8.48`), satisfying Chi-square assumptions:

- **`department` vs `met_target`** (`χ² = 43.13`, `p = 5.12e-11`): `sewing` met target **82.62%** of the time (`385/466`) vs. `finishing` **61.68%** (`206/334`).
- **`department` vs `productivity_level`** (`χ² = 80.66`, `p = 3.06e-18`): `sewing` clusters in Medium (`262/466`), while `finishing` splits between Low (`108`) and High (`135`).
- **`quarter` vs `productivity_level`** (`χ² = 52.17`, `p = 1.56e-08`): `Quarter5` has `23/32` High records, while `Quarter3` has `51/136` Low records.
- **`department` vs `day`** (`p = 0.872`), **`department` vs `quarter`** (`p = 0.713`), and **`day` vs `productivity_level`** (`p = 0.865`): not significant (`Fail to reject H0`).

### Group comparisons (Welch's t-test, Mann-Whitney U, ANOVA, Kruskal-Wallis)

- Significant differences across `department` (Welch `p = 2.86e-03`, Mann-Whitney `p = 2.66e-07`), `quarter` (ANOVA `p = 1.04e-04`, Kruskal `p = 1.44e-05`), `no_of_style_change` (ANOVA `p = 6.77e-12`, Kruskal `p = 1.13e-14`), and `team` (ANOVA `p = 2.17e-07`, Kruskal `p = 9.53e-09`); **`day`** is **not significant** (ANOVA `p = 0.576`, Kruskal `p = 0.563`).
- With **idle time** (`n = 14`, all in `sewing`), mean productivity collapses from **`0.7419` → `0.4696`** (`-0.2722`, or **36.7% lower**; only `2` of `14` rows met target).
- With a **style change**, mean productivity drops from **`0.7536`** (`0` changes) to **`0.6206`** (`1` change) and `0.6636` (`2` changes).
- Correlation and group differences show **association, not causation** — for instance, incentives or targets may reflect order difficulty or supervisor scheduling.

## 4. Predictive analytics

Target: `actual_productivity` on an **80/20 train-test split** (`640` train / `160` test, `random_state=8912`) and leak-free **5-fold cross-validation**, using `20` raw + engineered features (`37` encoded columns, training-only `wip` median `1,058.5`, and training-only `StandardScaler` for Linear Regression).

| Model | Test `R²` | Test RMSE | Test MAE | 5-Fold CV `R²` (Mean ± Std) | CV RMSE | CV MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gradient Boosting** | **`0.4905`** | **`0.1239`** | **`0.0797`** | **`0.4598 ± 0.0828`** | **`0.1246`** | `0.0820` |
| **Random Forest** | `0.4384` | `0.1301` | `0.0799` | `0.4577 ± 0.0782` | `0.1251` | **`0.0786`** |
| Linear Regression | `0.3158` | `0.1436` | `0.1022` | `0.2432 ± 0.0906` | `0.1478` | `0.1036` |
| Decision Tree | `-0.2052` | `0.1905` | `0.1127` | `0.0331 ± 0.1612` | `0.1670` | `0.0994` |

- **Best model:** **Gradient Boosting** leads on the 80/20 split (`R² = 0.4905`, `RMSE = 0.1239`, `MAE = 0.0797`) and 5-fold CV `R²` (`0.4598`), virtually tied with **Random Forest** (`CV R² = 0.4577`, lowest `CV MAE = 0.0786`). Unpruned **Decision Tree** overfits training noise (`Test R² = -0.2052`).
- **Hyperparameter tuning:** 5-fold `GridSearchCV` for Random Forest selected `max_depth=10`, `min_samples_split=5`, `n_estimators=100` (`CV R² = 0.4492`, holdout `Test R² = 0.4173`).
- **Top features (Gradient Boosting):** `targeted_productivity` (`0.2666`), `smv` (`0.1676`), `incentive` (`0.1434`), `no_of_workers` (`0.1256`), and `day_of_month` (`0.0523`).
- **Feature engineering & pre-shift check:** Domain features (`month`, `day_of_month`, `over_time_per_worker`, `incentive_per_worker`, `has_idle_time`, `has_style_change`, `wip_missing`) improved both ensembles (`RF`: `0.3929` → `0.4384`; `GB`: `0.4546` → `0.4905`). Restricting to **pre-shift inputs only** drops accuracy to `R² = 0.3858` (GB) and `0.3740` (RF), because `incentive`, `over_time`, `idle_time`, and `idle_men` are finalized during/after a shift.
- **Chronological date split (`0` overlapping dates):** Evaluated on unseen future dates (`2015-02-26` to `2015-03-11`, `166` rows), **Gradient Boosting** (`R² = 0.3655`, `RMSE = 0.1197`) and **Random Forest** (`R² = 0.3421`, `RMSE = 0.1219`) stayed bounded while **Linear Regression** collapsed (`R² = -746.0383`, `RMSE = 4.1076`) because it extrapolated wildly on the unseen `2015-03-09` finishing incentives (up to `2,880` vs max `119` in training).

## 5. Prescriptive analytics

1. **Reduce and prevent idle-time stoppages in `sewing`.** All `14` stoppage events occurred in `sewing`, dropping mean productivity from `0.7419` to `0.4696` (`-36.7%`; `idle_men r = -0.3004`). Prioritize preventive maintenance and rapid line-balancing support.
2. **Improve style changeover planning.** Productivity drops from `0.7536` (`0` changes) to `0.6206` (`1` change, Kruskal `p = 1.13e-14`; `sewing ρ = -0.3533`). Group similar styles and pre-stage trims and machine setups before switching.
3. **Audit and optimize incentives separately by department.** Inside `sewing`, `incentive` strongly tracks productivity (`r = +0.8029`, `ρ = +0.8521`; #3 Gradient Boosting feature `0.1434`), whereas `finishing` has only `6` extreme `2015-03-09` entries (`960–2,880`). Standardize logging first and test a controlled `finishing` pilot before scaling.
4. **Stabilize consistency and target-setting in `finishing`.** Despite a higher mean (`0.759` vs `0.721`), `finishing` hits targets only `61.68%` of the time vs `82.62%` in `sewing` (`χ² = 43.13`, `p = 5.12e-11`). Because finishing output rises with team size (`ρ = +0.3250`), keep teams adequately staffed and track `wip` there too.
5. **Avoid relying on excessive overtime.** `over_time` shows no positive gain (`sewing r = +0.0343`, `p = 0.460`; overall `ρ = -0.0873`). Focus on realistic targets (`#1` feature `0.2666`) and regular-hour efficiency.
6. **Support mid-month planning and lower-performing teams.** `Quarter3` shows the lowest output (`0.6973`, Kruskal `p = 1.44e-05`), and Teams `5–8` trail top Teams `1–4, 12` by `~0.10–0.12` (Kruskal `p = 9.53e-09`). Pair supervisors from top lines with weaker teams and review mid-month material flow.

### Limitations

- The dataset covers `59` working days (`Jan 1 – Mar 11, 2015`) from a single factory, so seasonal shifts outside Q1 are not captured and observed associations do not prove causation.
- Operational factors such as machine condition, fabric defects, and worker absenteeism are unrecorded, capping predictive `R²` at moderate levels (`~0.49` random split, `~0.46` 5-fold CV, `~0.37` future dates).

## Repository layout

```text
.
├── 233028912_G6_GarmentOfProductivity.ipynb                  # Main notebook (Colab-ready, executed 1–30)
├── productivity+prediction+of+garment+employees/
│   └── garments_worker_productivity.csv                      # Local CSV copy of UCI Dataset ID 597
├── docs/assets/
│   ├── hero.svg                                              # README banner & KPI cards
│   ├── pipeline.svg                                          # Five-stage visual workflow
│   └── results-summary.svg                                   # Target-met & model R² summary chart
├── README.md
└── .gitignore
```

## How to run

Open [`233028912_G6_GarmentOfProductivity.ipynb`](./233028912_G6_GarmentOfProductivity.ipynb) in **Google Colab** or **Jupyter Notebook** and select **Runtime → Run all**. The first code cells install `ucimlrepo` and pull UCI ID 597 directly:

```python
!pip install -q ucimlrepo
from ucimlrepo import fetch_ucirepo

df_full = fetch_ucirepo(id=597).data.original
df = df_full.sample(n=800, random_state=8912).reset_index(drop=True)
```
