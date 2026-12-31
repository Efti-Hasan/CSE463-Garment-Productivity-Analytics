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

Instead of just fitting a model, the notebook walks through data quality issues, tests whether observed differences are statistically meaningful, compares three regression models, and translates the evidence into practical factory actions — including honest notes on overfitting, small samples, and correlation vs. causation.

### Project at a glance

| Area | Detail |
| --- | --- |
| **Course / Group** | CSE 463 · Group `G6` |
| **Dataset** | [UCI ML Repository — ID 597](https://archive.ics.uci.edu/dataset/597) (`1,197` rows, `15` columns) |
| **Sample** | `800` rows, `random_state=1412` |
| **Notebook** | [`233031412_G6_ProductivityOfGarmentEmployees.ipynb`](./233031412_G6_ProductivityOfGarmentEmployees.ipynb) |
| **Statistical tests** | Spearman correlation · Chi-square · Fisher's exact · Mann-Whitney U · Kruskal-Wallis (`α = 0.05`) |
| **Models compared** | Linear Regression · Decision Tree (`max_depth=5`) · Random Forest (`n_estimators=300`) |
| **Best test result** | Random Forest — Test `R² = 0.490`, `RMSE = 0.126`, `MAE = 0.075` (Train `R² = 0.917`) |

## Analytics pipeline

<p align="center">
  <img src="docs/assets/pipeline.svg" alt="Five-stage workflow from data preparation through prescriptive actions" width="100%">
</p>

```mermaid
flowchart LR
    A["UCI ID 597<br/>1,197 rows"] --> B["Sample 800 rows<br/>seed = 1412"]
    B --> C["Clean & Inspect<br/>fix typo · flag WIP · check outliers"]
    C --> D["Descriptive<br/>stats · counts · plots"]
    C --> E["Diagnostic (α = 0.05)<br/>Spearman · Chi² / Fisher · MWU / KW"]
    C --> F["Predictive (80/20 split)<br/>Linear · Decision Tree · Random Forest"]
    D --> G["Prescriptive Actions<br/>5 evidence-based steps"]
    E --> G
    F --> G
```

## Key findings visually

<p align="center">
  <img src="docs/assets/results-summary.svg" alt="Target-met rates by key factor and Train vs Test R-squared comparison across three regression models" width="100%">
</p>

## 1. Understand and prepare the data

- Checked data types, missing values, duplicates (`0`), and unique category labels.
- Fixed the spelling mistake in `department` (`"sweing"` → `"sewing"`).
- Found **345 missing `wip` values**, every single one in `finishing` (`sewing` has `455` rows and zero missing `wip`).
- Kept all outlier rows because they can reflect real factory events, and noted:
  - `wip` reaches `23,122` and `incentive` reaches `1,200`.
  - `idle_time`, `idle_men`, and `no_of_style_change` are `0` in most rows, so every non-zero value is flagged by IQR.
  - The lowest `targeted_productivity` is `0.07`, which is far below the rest and may be an entry mistake.

## 2. Descriptive analytics

- Computed summary statistics and category counts across `department` (`sewing`: `455`, `finishing`: `345`), `quarter`, `day`, and `team`.
- `finishing` has a higher average productivity (**`0.762`**) than `sewing` (**`0.721`**), but its values are much more spread out.
- **Top teams:** Team 1 (`0.827`) and Team 3 (`0.809`). **Lowest teams:** Team 7 (`0.668`) and Team 8 (`0.670`).
- Average productivity looks almost flat across days of the week.
- `smv` and `no_of_workers` split into two clear groups because `sewing` and `finishing` operate very differently.

## 3. Diagnostic analytics

Every test section states its own `H0` and `H1` at `α = 0.05`.

### Correlation with `actual_productivity` (Spearman)

| Feature | Spearman `ρ` | `p`-value | Finding |
| --- | ---: | ---: | --- |
| `targeted_productivity` | `+0.438` | `9.79e-39` | Strongest positive relation |
| `no_of_style_change` | `-0.260` | `8.21e-14` | Weak negative relation |
| `incentive` | `+0.166` | `2.33e-06` | Weak positive relation |
| `idle_time` | `-0.165` | `2.57e-06` | Weak negative relation |
| `smv` | `-0.148` | `2.73e-05` | Weak negative relation |
| `over_time` | `-0.105` | `2.98e-03` | Weak negative relation |
| `wip` | `-0.093` | `8.76e-03` | Very weak negative relation |
| `no_of_workers` | `-0.067` | `5.88e-02` | Not significant (`p > 0.05`) |

### Meeting the target (Chi-square & Fisher's exact test)

- **`department`** (`χ² = 56.77`, `p = 4.89e-14`): `sewing` met target **84.2%** of the time vs. `finishing` **60.3%**.
- **`team`** (`χ² = 50.94`, `p = 4.24e-07`): ranges from **90.3%** (Team 3) down to **52.8%** (Team 8).
- **`day`** (`p = 0.491`) and **`style_change`** (`p = 0.848`): not significant.
- **`idle`** had an expected count below 5, so **Fisher's exact test** was used (`p = 5.08e-05`). Only **4 of 16 rows** with idle time met the target (small sample size).

### Group comparisons (Mann-Whitney U / Kruskal-Wallis)

- Significant differences across `department` (`p = 3.00e-07`), `idle` (`p = 3.10e-06`), `style_change` (`p = 1.61e-13`), and `team` (`p = 8.47e-15`); not significant across `day` (`p = 0.826`).
- With **idle time**, mean productivity drops from **`0.743` → `0.511`**.
- With a **style change**, mean productivity drops from **`0.753` → `0.623`** (targets are also lowered from `0.736` → `0.669`, which explains why the target-met rate stays flat).
- In **`sewing`**, rows with `incentive > 0` (`n = 388`) met the target **92.3%** of the time (mean `0.753`) vs. **37.3%** without incentive (`n = 67`, mean `0.534`). This shows a **relation, not causation**, since incentives may be given after a team performs well.

## 4. Predictive analytics

Target: `actual_productivity` on an **80/20 train-test split** (`random_state=1412`), with one-hot encoded `quarter`, `department`, `day`, and `team`.

| Model | Train `R²` | Test `R²` | RMSE | MAE |
| --- | ---: | ---: | ---: | ---: |
| **Random Forest** | `0.917` | **`0.490`** | **`0.126`** | **`0.075`** |
| Linear Regression | `0.308` | `0.354` | `0.142` | `0.105` |
| Decision Tree | `0.531` | `0.293` | `0.148` | `0.096` |

- **Best model:** **Random Forest** leads on every test metric, likely because the relationships are non-linear and averaging many trees handles them better than a single tree or straight line.
- **Overfitting note:** Train `R²` (`0.917`) is much higher than Test `R²` (`0.490`), so predictions are only moderately accurate.
- **Top features:** `targeted_productivity` (`0.234`), `smv` (`0.152`), `incentive` (`0.122`), `over_time` (`0.108`), and `no_of_workers` (`0.081`).
- **Real-world limit:** `incentive`, `over_time`, and `idle_time` may only be known *after* the work is done, so this model cannot fully predict productivity before a shift begins.

## 5. Prescriptive analytics

1. **Cut down idle time.** Check machines and material supply regularly (*`0.511` vs `0.743`*, though only `16` rows had idle time).
2. **Plan style changes better.** Group similar styles and prepare ahead before switching (*`0.623` vs `0.753`*).
3. **Give more attention to finishing.** Investigate why results swing so widely and start recording its WIP (*`60.3%` vs `84.2%`* target-met rate).
4. **Help weaker teams.** Compare workflows of Teams 1 and 3 (`0.827`, `0.809`) with Teams 7 and 8 (`0.668`, `0.670`).
5. **Pilot the incentive plan before spending more.** Test it on a subset of sewing teams first (*`92.3%` vs `37.3%`*, relation does not prove causation).

### Limitations

- The dataset covers only about two and a half months of observational data, so results show relations rather than proof of cause.
- Important operational factors like machine condition and worker absenteeism are not recorded.

## Repository layout

```text
.
├── 233031412_G6_ProductivityOfGarmentEmployees.ipynb   # Main notebook (Colab-ready, executed 1–13)
├── docs/assets/
│   ├── hero.svg                                        # README banner & KPI cards
│   ├── pipeline.svg                                    # Five-stage visual workflow
│   └── results-summary.svg                             # Target-met & model R² summary chart
├── README.md
└── .gitignore
```

## How to run

Open [`233031412_G6_ProductivityOfGarmentEmployees.ipynb`](./233031412_G6_ProductivityOfGarmentEmployees.ipynb) in **Google Colab** or **Jupyter Notebook** and select **Runtime → Run all**. The first code cell installs `ucimlrepo` and pulls UCI ID 597 directly:

```python
!pip install -q ucimlrepo
from ucimlrepo import fetch_ucirepo

raw = fetch_ucirepo(id=597).data.original
df = raw.sample(n=800, random_state=1412).reset_index(drop=True)
```
