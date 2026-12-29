# Productivity Prediction of Garment Employees — Four Stages of Data Analytics

CSE 463 (Machine Learning for Big Data Analytics 2) assignment analyzing **UCI Machine Learning Repository Dataset ID 597** (*Productivity Prediction of Garment Employees*).

- **Student ID:** `233031412`
- **Group:** `G6`
- **Dataset:** [UCI ML Repository — ID 597](https://archive.ics.uci.edu/dataset/597) (1,197 rows, 15 columns)
- **Individual Sample:** `800` rows, `random_state = 1412` (last 4 digits of Student ID)
- **Main Notebook:** [`233031412_G6_ProductivityOfGarmentEmployees.ipynb`](./233031412_G6_ProductivityOfGarmentEmployees.ipynb)

---

## Repository Structure

```text
.
├── 233031412_G6_ProductivityOfGarmentEmployees.ipynb   # Executed Colab notebook (all outputs & plots saved)
├── README.md                                           # Full project documentation
└── .gitignore
```

---

## Data Loading

```python
!pip install -q ucimlrepo
from ucimlrepo import fetch_ucirepo

raw = fetch_ucirepo(id=597).data.original
df_raw = raw.sample(n=800, random_state=1412).reset_index(drop=True)
```

---

## Summary of the Four Stages

### 1. Understand and Prepare the Data
- Documented all 15 columns from the UCI dataset page.
- Checked data types, missing values, duplicates (`0`), and categorical labels.
- **Key data issues found & handled:**
  - Fixed spelling typo in `department`: `'sweing'` → `'sewing'`.
  - All **345 missing `wip` values (43.12%)** belong strictly to the `finishing` department (`sewing` has 0 missing). Filled missing `wip` with `0` and added a `wip_applicable` flag (`1` for sewing, `0` for finishing).
  - Kept `Quarter5` (Jan 29 and Jan 31, 2015), **89 fractional `.5` rows** in `no_of_workers` (shared workers), and **26 rows** with `actual_productivity > 1.0`.
  - Identified two single-day spike clusters during IQR outlier checks:
    - **4 rows** with `wip > 5,000` (all `sewing`, all on `2015-02-02`)
    - **5 rows** with `incentive > 500` BDT (all `finishing`, all on `2015-03-09`)
  - Kept genuine outlier events and used non-parametric tests and outlier-robust models where appropriate.

### 2. Descriptive Analytics
- Computed mean, median, mode, standard deviation, IQR, min/max, skewness, and kurtosis.
- Overall target-met rate: **73.9%** (`591 / 800`).
- **Department comparison:**
  - `sewing`: `455` rows, mean `0.721`, std `0.153`, target-met rate **84.2%**, avg workers `~53`, avg SMV `~23.4`.
  - `finishing`: `345` rows, mean `0.762`, std `0.194`, target-met rate **60.3%**, avg workers `~10`, avg SMV `~3.9`.
- Visualized distributions (histograms/KDE), group comparisons (boxplots by department, day, quarter, and team), 5-day rolling daily trends, and a Team × Department heatmap.

### 3. Diagnostic Analytics
Tested hypotheses at $\alpha = 0.05$ using methods matched to column types:
- **Numeric vs Numeric:** Pearson and Spearman correlations.
  - Strongest positive driver: `targeted_productivity` (`Spearman rho = 0.438`, `p < 1e-38`).
  - `incentive` looks weak in Pearson (`r = 0.064`) due to the `2015-03-09` spikes, but Spearman is clearly significant (`rho = 0.166`, `p = 2.33e-06`).
- **Categorical vs Categorical (`met_target`):** Chi-Square test of independence.
  - Significant for `department`, `team`, and `has_idle`; not significant for `quarter`, `day`, or `has_style_change`.
- **Group difference tests (`actual_productivity`):** Welch's t-test / Mann-Whitney U and One-Way ANOVA / Kruskal-Wallis.
  - **Idle events (`n=16`):** average productivity drops from `0.743` → `0.511` (`p = 3.10e-06`), target-met rate falls from `74.9%` → `25.0%`.
  - **Style changes (`n=89`):** average productivity drops from `0.753` → `0.623` (`p = 1.61e-13`). Management lowers targets on changeover days, which keeps `met_target` Chi-Square non-significant (`p = 0.848`).
  - **Sewing incentives:** positive incentives (`n=388`) achieve **92.3%** target-met rate (mean `0.753`) vs **37.3%** without incentives (`n=67`, mean `0.534`).
  - **`team` and `quarter`** show significant differences (`Kruskal p = 8.47e-15` for team); **`day` of the week** does not (`Kruskal p = 0.826`).

### 4. Predictive Analytics
- **Target:** `actual_productivity` (continuous regression task).
- **Split & Preprocessing:** 80/20 train-test split (`random_state=1412`), scikit-learn `Pipeline` + `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`), fit strictly on training data. Outcome-derived columns and raw `date` excluded to prevent data leakage.
- **5-Fold Cross-Validation & Test Set Results:**

| Model | CV R² (Mean) | Test R² | Test RMSE | Test MAE |
| :--- | ---: | ---: | ---: | ---: |
| **SVR (RBF)** | `0.324` | **`0.5430`** | **`0.1190`** | `0.0816` |
| **Random Forest (Tuned)** | **`0.397`** | `0.5389` | `0.1195` | **`0.0733`** |
| Random Forest | `0.375` | `0.5199` | `0.1220` | `0.0736` |
| Gradient Boosting | `0.384` | `0.5082` | `0.1235` | `0.0787` |
| Linear Regression | `-9.282` | `0.4437` | `0.1313` | `0.0928` |
| Ridge (`alpha=10`) | `-0.114` | `0.4156` | `0.1346` | `0.0972` |
| Decision Tree | `0.170` | `0.3562` | `0.1413` | `0.0880` |

- **Best Tuned Random Forest Params:** `n_estimators=200`, `min_samples_split=2`, `min_samples_leaf=4`, `max_features=0.5`, `max_depth=None`.
- **Why non-linear models win:** Extreme outliers (`wip = 23,122`, `incentive = 1,200`, `idle_time = 300`) destabilize linear models across CV folds, while `SVR (RBF)` and tuned `Random Forest` remain robust and capture non-linear feature interactions.

### 5. Prescriptive Analytics
1. **Reduce idle time** via preventive maintenance and faster line balancing (`0.743` → `0.511` drop on idle days; hit rate `74.9%` → `25.0%`).
2. **Batch similar styles and pre-stage changeovers** to cut the `0.130` productivity drop on style-change days (`0.753` → `0.623`).
3. **Stabilize `finishing` and begin tracking its WIP** (currently 100% missing, std `0.194` vs `0.153`, hit rate `60.3%` vs `84.2%`).
4. **Maintain consistent, modest incentives in `sewing`** rather than one-day spikes (`92.3%` vs `37.3%` target-met rate).
5. **Coach lower-performing teams** using top teams' practices (Team 1: `0.827`, Team 3: `0.809` vs Team 7: `0.668`, Team 8: `0.670`) and **audit ERP logs** for single-day spikes (`2015-02-02` WIP and `2015-03-09` incentive).

---

## Limitations
- Observational data covering ~10 weeks (Jan 1 – Mar 11, 2015); correlation does not imply causation and seasonal effects are not observed.
- External factors such as fabric quality, machine age, absenteeism, and temperature are not included in the dataset.

---

## How to Run
Open `233031412_G6_ProductivityOfGarmentEmployees.ipynb` in **Google Colab** or **Jupyter Notebook**, install `ucimlrepo` (already included in the first cell), and run all cells (`Runtime → Run all`).
