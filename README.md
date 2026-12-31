# Garment Worker Productivity Analysis

An end-to-end data analytics project that studies garment team productivity, tests operational patterns, compares regression models, and turns the findings into practical management recommendations.

## Project Overview

This project analyzes the UCI **Productivity Prediction of Garment Employees** dataset (ID `597`). The notebook takes a reproducible sample of 800 records with `random_state=8912` and investigates how department, targets, incentives, work-in-progress, overtime, idle time, style changes, and team characteristics relate to `actual_productivity`.

The analysis is organized around four questions:

- How do sewing and finishing compare in productivity and target achievement?
- Which operational factors have meaningful relationships with productivity?
- How accurately can production-day productivity be predicted?
- What actions could factory managers test in response to the findings?

## Analysis Workflow

1. **Load and prepare data** — inspect data types, clean category labels, convert dates, check duplicates and missing values, and review outliers.
2. **Describe productivity** — summarize distributions and compare departments, teams, days, quarters, targets, and dates.
3. **Test observed patterns** — use Pearson and Spearman correlations, chi-square tests, Welch's t-test, Mann–Whitney U, ANOVA, and Kruskal–Wallis tests.
4. **Build predictive models** — compare Linear Regression, Decision Tree, Random Forest, and Gradient Boosting, with leak-aware preprocessing, cross-validation, feature engineering, and a chronological split.
5. **Recommend operational actions** — connect the statistical and model findings to practical ideas for idle-time reduction, changeovers, incentive tracking, staffing, overtime, and team support.

## Key Findings

- The sample contains 800 records and no exact duplicate rows. All 334 missing `wip` values are from the finishing department; the notebook retains a missingness indicator and handles imputation within the training data.
- Finishing has a higher mean productivity (`0.7592` vs. `0.7212` for sewing), but a lower target-achievement rate (`61.68%` vs. `82.62%`).
- Incentive has a strong positive association with productivity within sewing (Pearson `r = 0.8029`), while six unusually high finishing incentive entries are concentrated on one date. The notebook treats these as a data-quality concern rather than a general incentive pattern.
- Style changes and idle time are associated with lower productivity. Day of the week, by contrast, does not show a significant difference in the group-comparison tests.
- Gradient Boosting performs best on the notebook's random 80/20 split (MAE `0.0797`, RMSE `0.1239`, R² `0.4905`). In five-fold cross-validation it is nearly tied with Random Forest (mean R² about `0.46`), and its R² falls to `0.3655` on the date-based split. This indicates moderate predictive performance, not a production-ready forecast.
- The notebook proposes six pilotable actions: prevent sewing idle-time stoppages, prepare for style changeovers, audit incentive records by department, review finishing staffing and targets, avoid relying on overtime alone, and support lower-performing teams during mid-month periods.

These are observational findings from one factory's January–March 2015 records. Correlation does not establish causation; operational changes should be tested before they are adopted as policy.

## Project Files

| File | Description |
| --- | --- |
| [`233028912_G6_GarmentProductivity.ipynb`](./233028912_G6_GarmentProductivity.ipynb) | Notebook containing the analysis, statistical tests, models, visualizations, and recommendations. |
| [`productivity+prediction+of+garment+employees/garments_worker_productivity.csv`](./productivity+prediction+of+garment+employees/garments_worker_productivity.csv) | CSV copy of the garment productivity dataset. |

## Run the Notebook

The notebook loads the dataset from the UCI repository using `ucimlrepo`, so an internet connection is needed when running its data-loading cell. It then draws the same 800-row sample using the fixed seed.

Install the libraries in a Python environment:

```bash
python -m pip install ucimlrepo pandas numpy matplotlib seaborn scipy scikit-learn jupyter
```

Start Jupyter, open `233028912_G6_GarmentProductivity.ipynb`, and run the cells from top to bottom:

```bash
jupyter lab
```

The notebook also includes a `ucimlrepo` install cell for Google Colab.

## Data Source

UCI Machine Learning Repository, [Productivity Prediction of Garment Employees](https://archive.ics.uci.edu/dataset/597). The analysis uses the repository's original dataset and a reproducible 800-row sample.
