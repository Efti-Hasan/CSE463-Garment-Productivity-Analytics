# Productivity Prediction of Garment Employees

CSE 463 assignment working through the four stages of data analytics on **UCI Machine Learning Repository Dataset ID 597** (*Productivity Prediction of Garment Employees*).

- **Student ID:** `233031412`
- **Group:** `G6`
- **Dataset:** [UCI ML Repository — ID 597](https://archive.ics.uci.edu/dataset/597) (1,197 rows, 15 columns)
- **Sample:** 800 rows (`random_state=1412`)
- **Notebook:** [`233031412_G6_ProductivityOfGarmentEmployees.ipynb`](./233031412_G6_ProductivityOfGarmentEmployees.ipynb)

## Files

```text
.
├── 233031412_G6_ProductivityOfGarmentEmployees.ipynb
├── README.md
└── .gitignore
```

## Loading the Data

```python
!pip install -q ucimlrepo
from ucimlrepo import fetch_ucirepo

raw = fetch_ucirepo(id=597).data.original
df = raw.sample(n=800, random_state=1412).reset_index(drop=True)
```

## Summary of Findings

### 1. Understand and Prepare the Data
- Checked data types, missing values, duplicates (`0`), and categorical labels.
- Fixed the spelling mistake in `department` (`"sweing"` → `"sewing"`).
- `wip` is missing in **345 rows**, all in `finishing` (`sewing` has 455 rows with no missing `wip`).
- Checked outliers: `wip` reaches `23,122`, `incentive` reaches `1,200`, and the lowest `targeted_productivity` is `0.07` (likely an entry mistake). `idle_time`, `idle_men`, and `no_of_style_change` are zero in most rows, so non-zero entries appear as outliers. All rows were kept and analyzed with outlier-robust methods.

### 2. Descriptive Analytics
- Computed summary statistics and counts for `department` (`sewing`: 455, `finishing`: 345), `quarter`, `day`, and `team`.
- `finishing` has a higher average productivity (`0.762`) than `sewing` (`0.721`), but with a wider spread.
- Top teams on average: **Team 1 (`0.827`)** and **Team 3 (`0.809`)**. Lowest teams: **Team 7 (`0.668`)** and **Team 8 (`0.670`)**.
- Productivity looks very similar across days of the week.
- `smv` and `no_of_workers` split into two distinct groups because `sewing` and `finishing` operate very differently.

### 3. Diagnostic Analytics
Each test section explicitly states `H0` and `H1` at $\alpha = 0.05$:

- **Spearman correlation** with `actual_productivity`:
  - Strongest positive relation: `targeted_productivity` (`rho = 0.438`, `p = 9.79e-39`).
  - Negative relations: `no_of_style_change` (`rho = -0.260`), `idle_time` (`rho = -0.165`), `smv` (`rho = -0.148`).
  - Positive relation: `incentive` (`rho = 0.166`, `p = 2.33e-06`).
  - `no_of_workers` is not significant (`rho = -0.067`, `p = 0.059`).
- **Chi-square & Fisher's exact test** (vs `met_target`):
  - `department` (`chi2 = 56.77`, `p = 4.89e-14`): `sewing` met target **84.2%** of the time vs `finishing` **60.3%**.
  - `team` (`chi2 = 50.94`, `p = 4.24e-07`): ranges from **90.3%** (Team 3) down to **52.8%** (Team 8).
  - `day` (`p = 0.491`) and `style_change` (`p = 0.848`) are not significant.
  - `idle` had a small expected count, so **Fisher's exact test** was used (`p = 5.08e-05`). Only **4 of 16 rows** with idle time met the target (small sample size noted).
- **Group comparisons** (Mann-Whitney U / Kruskal-Wallis):
  - Significant differences by `department` (`p = 3.00e-07`), `idle` (`p = 3.10e-06`), `style_change` (`p = 1.61e-13`), and `team` (`p = 8.47e-15`); not significant by `day` (`p = 0.826`).
  - With idle time, average productivity drops from `0.743` to `0.511`.
  - With a style change, average productivity drops from `0.753` to `0.623` (average target is also lowered: `0.669` vs `0.736`).
  - In `sewing`, rows with `incentive > 0` met the target **92.3%** of the time (mean `0.753`, `n=388`) vs **37.3%** without incentive (mean `0.534`, `n=67`). This shows a relation, not causation, because incentives may be awarded after strong performance.

### 4. Predictive Analytics
- 80/20 train-test split (`random_state=1412`), predicting `actual_productivity` with one-hot encoded categorical features (`quarter`, `department`, `day`, `team`).

| Model | Train R² | Test R² | RMSE | MAE |
| :--- | ---: | ---: | ---: | ---: |
| **Random Forest** | `0.917` | **`0.490`** | **`0.126`** | **`0.075`** |
| Linear Regression | `0.308` | `0.354` | `0.142` | `0.105` |
| Decision Tree | `0.531` | `0.293` | `0.148` | `0.096` |

- **Random Forest** performs best on the test set (`R² = 0.490`, `MAE = 0.075`), though its high Train R² (`0.917`) shows overfitting.
- Top features: `targeted_productivity` (`0.234`), `smv` (`0.152`), `incentive` (`0.122`), `over_time` (`0.108`), and `no_of_workers` (`0.081`).
- Because `incentive`, `over_time`, and `idle_time` may only be known after work is completed, the model cannot fully predict productivity before a shift starts.

### 5. Prescriptive Analytics
1. **Cut down idle time** through regular machine checks and material supply (`0.511` vs `0.743`, 16 rows with idle time).
2. **Plan style changes better** by grouping similar styles and preparing ahead (`0.623` vs `0.753`).
3. **Give more attention to finishing** and start tracking its WIP (`60.3%` vs `84.2%` target-met rate).
4. **Help weaker teams** by sharing practices from Teams 1 and 3 (`0.827`, `0.809`) with Teams 7 and 8 (`0.668`, `0.670`).
5. **Test the incentive plan** on a few sewing teams before expanding spending (`92.3%` vs `37.3%`, correlation does not prove causation).

## Limitations
- Covers only about two and a half months of observational data, so findings show relations rather than proof of cause.
- Factors such as machine condition and worker absenteeism are not included in the dataset.

## How to Run
Open `233031412_G6_ProductivityOfGarmentEmployees.ipynb` in **Google Colab** or **Jupyter Notebook** and run all cells (`Runtime → Run all`). The first code cell installs `ucimlrepo` automatically.
