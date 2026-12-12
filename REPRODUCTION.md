# Reproduction notes

## Local data contract

Use a matching licensed export for the original universe. Put the following CSVs in the ignored `data/` directory.

| Filename | Input fields and conventions |
|---|---|
| CRSP.csv | `PERMNO, MthCalDt, Ticker, SICCD, MthRet, MthCap`. Monthly return in decimal units and positive market capitalization. |
| Financial_Ratios_Suite.csv | `permno, public_date` and the 66 named ratio columns in [prepare_data.py](src/prepare_data.py). The archived dividend yield field uses percentage strings. |
| FF5_Momentum.csv | `dateff, rf`. Monthly risk-free return in the same units as stock returns. |

The [builder](src/build_panel.py) uses six security exclusions specific to the original sample. Review them before adapting the code. It uses month t return, compounded returns from t−11 through t−1, trailing 12-month volatility and log market capitalization. Reindexing gaps prevents a later available return from substituting for a missing next month. The model target is one only for returns strictly above the eligible cross-sectional median.

The filters and sample universe can affect the result. The approach assumes a disclosure dated in month t is available when forming the month-end prediction. Annual validation folds are defined by formation month. Early observations with incomplete price histories use training-fold imputation. A wholly missing training column defaults to zero for imputation. Holdout returns are used to construct labels in the local panel but the replay passes only development observations to model fitting and scoring.

## What was checked

1. Rebuilt the 11,941 × 78 panel from the supplied exports and compared every column to the archived modeling panel at a numeric tolerance of 1e−10. The split contains 10,492 development rows and 1,449 held-out rows.
2. Recomputed pooled AUCs and all nine paired confidence intervals from archived validation predictions. The reported estimates and bounds matched within 1e−10.
3. Refit the selected models on both the archived and rebuilt panels with scikit-learn 1.7.2. The [comparison table](results/reproduction.csv) records both replays. Logistic and single-tree pooled AUCs matched. The price-only forest differed by about 0.00000022. Boosting differed by up to 0.00142. Both panel versions gave the same replay values, so the cause of the small differences remains unresolved.

The [evaluation script](src/evaluate.py) reuses the saved tree, forest and boosting settings. Reference logistic C is 0.01 for ratios and 0.001 for price and combined features. AUC intervals compare each candidate against logistic on the same feature set. In the replay, a month sampled three times gives each row in that month weight three.

## Notebook workflow

```bash
python -m pip install -r notebooks/requirements.txt
python -m jupyterlab
```

Open the two notebooks in numbered order after building the local panel. Their working directories should be the repository root or `notebooks/`. In the original team terminology, P1 prepared the panel, P2 evaluated the trees and P3 handled downstream testing. The shared preparation scripts and notebooks here have portable paths and stripped cell outputs. The optional test switches default to false. The notebook grid search can take substantially longer than the selected-model replay. Only the replay and standalone tests were executed for this release.

The archived results in `results/` stay separate from new runs under `output/`, `src/output/` and `notebooks/output/`. Licensed inputs, row-level predictions and serialized estimators are excluded from version control.
