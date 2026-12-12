import numpy as np
import pandas as pd
from pathlib import Path

DATA_FILE = Path(__file__).parent / "output" / "model_data.csv"
SEED = 42

PRICE_FEATURES = ["ret_1m", "mom_12", "vol_12", "log_mcap"]

RATIO_CATEGORIES = {
    "valuation":     ["CAPEI", "bm", "evm", "pe_op_basic", "pe_op_dil", "pe_exi", "pe_inc",
                      "ps", "pcf", "dpr", "ptb", "divyield"],
    "profitability": ["npm", "opmbd", "opmad", "gpm", "ptpm", "cfm", "roa", "roe", "roce",
                      "efftax", "aftret_eq", "aftret_invcapx", "aftret_equity",
                      "pretret_noa", "pretret_earnat", "GProf"],
    "capitalization":["equity_invcap", "debt_invcap", "totdebt_invcap", "capital_ratio"],
    "financial_soundness": ["int_debt", "int_totdebt", "cash_lt", "invt_act", "rect_act",
                      "debt_at", "debt_ebitda", "short_debt", "curr_debt", "lt_debt",
                      "profit_lct", "ocf_lct", "cash_debt", "fcf_ocf", "lt_ppent", "dltt_be"],
    "solvency":      ["debt_assets", "debt_capital", "de_ratio", "intcov", "intcov_ratio"],
    "liquidity":     ["cash_ratio", "quick_ratio", "curr_ratio"],
    "efficiency":    ["inv_turn", "at_turn", "rect_turn", "pay_turn", "sale_invcap", "sale_equity"],
    "other":         ["rd_sale", "adv_sale", "staff_sale", "accrual"],
}
RATIO_FEATURES = [v for vs in RATIO_CATEGORIES.values() for v in vs]

FEATURE_SETS = {
    "ratios":   RATIO_FEATURES,
    "price":    PRICE_FEATURES,
    "combined": RATIO_FEATURES + PRICE_FEATURES,
}

FEATURE_CATEGORY = {v: k for k, vs in RATIO_CATEGORIES.items() for v in vs}
FEATURE_CATEGORY.update({v: "price_history" for v in PRICE_FEATURES})

def load_all():

    return pd.read_csv(DATA_FILE)

def load_dev():

    df = load_all()
    return df[df["split"] == "dev"].reset_index(drop=True)

class Preprocessor:
    """Clip at training quantiles, impute medians and optionally standardize."""

    def __init__(self, lower=0.01, upper=0.99, scale=False):
        self.lower, self.upper, self.scale = lower, upper, scale

    def fit(self, X: pd.DataFrame):
        # Fit clipping and imputation on training rows only. Empty features default to zero.
        X = X.astype(float)
        self.cols_ = list(X.columns)
        self.lo_ = X.quantile(self.lower)
        self.hi_ = X.quantile(self.upper)
        Xc = X.clip(self.lo_, self.hi_, axis=1)
        self.med_ = Xc.median().fillna(0.0)
        Xc = Xc.fillna(self.med_)
        if self.scale:
            self.mu_ = Xc.mean()
            self.sd_ = Xc.std(ddof=0).replace(0, 1.0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[self.cols_].astype(float)
        X = X.clip(self.lo_, self.hi_, axis=1).fillna(self.med_)
        if self.scale:
            X = (X - self.mu_) / self.sd_
        return X

    def fit_transform(self, X):
        return self.fit(X).transform(X)

VAL_YEARS = list(range(2016, 2024))

def expanding_folds(df, val_years=VAL_YEARS):

    # Validation folds contain one calendar year each.
    for vy in val_years:
        tr = df.index[df["year"] < vy]
        va = df.index[df["year"] == vy]
        if len(va):
            yield vy, tr, va

def save_predictions(df_rows, proba, model, feature_set, stage, out_dir=None):

    if stage not in {"dev", "test"}:
        raise ValueError("stage must be 'dev' or 'test'")
    if set(df_rows["split"]) != {stage}:
        raise ValueError(f"prediction rows must all belong to split={stage!r}")
    proba = np.asarray(proba)
    if len(proba) != len(df_rows):
        raise ValueError("proba and df_rows must have the same length")
    out_dir = Path(out_dir or Path(__file__).parent / "output")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = df_rows[["PERMNO", "ym", "split"]].copy()
    out["proba"] = proba
    path = out_dir / f"preds_{model}_{feature_set}_{stage}.csv"
    out.to_csv(path, index=False)
    return path
