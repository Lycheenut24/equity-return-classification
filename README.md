# Can tree models beat logistic regression on monthly stock returns?

**The validation evidence is inconclusive.** With all 70 features, the decision tree achieved a pooled AUC of 0.5156 against 0.5009 for reference logistic regression. The estimated gain was +0.0147, with a 95% month-block bootstrap interval of **−0.0100 to +0.0387**. All nine model comparisons included zero.

![Pooled validation AUC differences for trees, forests and boosting against logistic regression across three feature sets](results/auc_intervals.svg)

## Experiment

At the end of each month, predict whether a stock's **next-month excess return** exceeds the median among eligible stocks. The panel contains 11,941 firm-months across 65 securities. Financial ratios enter by public release month. Price features use current and earlier observations.

| Feature set | Logistic reference | Decision tree | Random forest | Gradient boosting |
|---|---:|---:|---:|---:|
| Accounting ratios · 66 | 0.5042 | 0.5050 | 0.5005 | 0.5100 |
| Price history · 4 | 0.5151 | 0.5044 | 0.5087 | 0.5058 |
| Combined · 70 | 0.5009 | 0.5156 | 0.5058 | 0.5125 |

These are **pooled validation AUCs** from 6,019 predictions per model across 96 months. The [bootstrap table](results/nonlinearity_auc_bootstrap.csv) contains the differences and interval endpoints. The annual means in the [tree](results/tree_results_for_report.csv) and [ensemble](results/rf_results_for_report.csv) tables give each validation year equal weight.

- **Time split.** Train initially on 2010–2015 and validate on 2016. Expand the training set by one year at a time through the 2023 validation fold. The 2024-01 to 2025-11 holdout remains outside these results.
- **Model selection.** Fit clipping bounds and median imputation on each training fold. Standardize only for logistic regression. The tree searches prefer simpler candidates within one standard error of the best mean annual AUC.
- **Uncertainty.** Resample whole calendar months 2,000 times with replacement. Use the same draws across models, preserving within-month dependence. These intervals condition on the selected models and do not account for all tuning uncertainty or serial dependence across months.
- **Interpretability.** Market capitalization led the [forest permutation ranking](results/permutation_importance_rf.csv). Its importance varied by year. The [ensemble notebook](notebooks/02_ensembles.ipynb) also examines correlated features and partial dependence.

## Try it without market data

Use Python 3.12 in a fresh environment. From the repository root, run

```bash
python -m pip install -r requirements.txt
python src/evaluate.py
python -m unittest discover -s tests -v
```

The demo creates a **synthetic** panel, fits four classifiers on the combined features with a smaller forest, and runs 100 paired bootstrap draws. Its results go to `output/synthetic.csv`. The table above comes from archived research predictions.

## Reproduce with local data

See the [data contract and verification notes](REPRODUCTION.md). With the three licensed exports in `data/`, run

```bash
python src/build_panel.py
python src/evaluate.py --panel src/output/model_data.csv --draws 2000
```

The script replays the selected configurations. For the original grid searches, figures and feature analysis, install `notebooks/requirements.txt` and run [01 · Decision tree](notebooks/01_decision_tree.ipynb) followed by [02 · Ensembles](notebooks/02_ensembles.ipynb).

## Scope

This is the data preparation and tree-modeling portion of a team financial machine learning project. The logistic comparator is the notebook's reference implementation. This release includes a new standalone evaluation script and tests. Raw vendor data, security-level forecasts and fitted models are excluded. The small universe and repeated use of validation years for tuning limit generalization. No final holdout performance or portfolio return is claimed.
