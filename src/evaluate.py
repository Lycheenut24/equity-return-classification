"""Replay selected configurations with annual folds and paired month resampling."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from prepare_data import FEATURE_SETS, SEED, Preprocessor, expanding_folds

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_C = {"ratios": 0.01, "price": 0.001, "combined": 0.001}


def demo_panel():
    """Small artificial panel with a weak nonlinear signal and deliberately missing values."""
    rng = np.random.default_rng(SEED)
    months = pd.period_range("2010-01", "2023-12", freq="M").repeat(20)
    x = rng.normal(size=(len(months), 70))
    scores = (x[:, 1] * x[:, -2] * 0.25 + rng.normal(size=len(x))).reshape(-1, 20)
    x[rng.random(x.shape) < 0.03] = np.nan
    df = pd.DataFrame(x, columns=FEATURE_SETS["combined"])
    df["y"] = (scores > np.median(scores, axis=1, keepdims=True)).ravel().astype(int)
    df["ym"], df["year"] = months.astype(str), months.year
    df["PERMNO"], df["split"] = np.tile(np.arange(20), len(months) // 20), "dev"
    return df


def models(group, demo):
    def settings(name):
        return json.loads((ROOT / "results" / f"settings_{name}.json").read_text())

    forest = settings("rf")["chosen"][group]
    gb = settings("gb")
    if demo:
        forest["n_estimators"] = 20
    return {
        "logitref": LogisticRegression(C=REFERENCE_C[group], max_iter=5000, random_state=SEED),
        "tree": DecisionTreeClassifier(random_state=SEED, **settings("tree")["chosen"][group]),
        "rf": RandomForestClassifier(random_state=SEED, n_jobs=2, **forest),
        "gb": HistGradientBoostingClassifier(**gb["fixed"], **gb["chosen"][group]),
    }


def predict(df, group, demo=False):
    df = df.loc[df.split.eq("dev")].copy().reset_index(drop=True)
    if df.duplicated(["ym", "PERMNO"]).any() or not df.year.between(2010, 2023).all():
        raise ValueError("Check duplicate security-months and development dates")
    if not (pd.to_datetime(df.ym, format="%Y-%m").dt.year == df.year).all():
        raise ValueError("Year disagrees with formation month")
    cols = FEATURE_SETS[group]
    parts = []
    for year, tr, va in expanding_folds(df):
        pred = df.loc[va, ["year", "ym", "PERMNO", "y"]].copy()
        for name, model in models(group, demo).items():
            transform = Preprocessor(scale=name == "logitref")
            x_train = transform.fit_transform(df.loc[tr, cols])
            x_val = transform.transform(df.loc[va, cols])
            model.fit(x_train, df.loc[tr, "y"])
            pred[name] = model.predict_proba(x_val)[:, 1]
        parts.append(pred)
    if len(parts) != 8:
        raise ValueError("Expected all eight validation years")
    return pd.concat(parts, ignore_index=True)


def summarize(pred, draws):
    names = ["logitref", "tree", "rf", "gb"]
    y, p = pred.y.to_numpy(), pred[names].to_numpy()
    yearly = np.array([[roc_auc_score(g.y, g[n]) for n in names]
                       for _, g in pred.groupby("year")])
    pooled = np.array([roc_auc_score(y, scores) for scores in p.T])
    # A sampled month has the same multiplicity for every stock and every model.
    rng = np.random.default_rng(SEED)
    month, keys = pd.factorize(pred.ym, sort=True)
    boot = np.empty((draws, len(names)))
    for i in range(draws):
        sample = rng.integers(len(keys), size=len(keys))
        weights = np.bincount(sample, minlength=len(keys))[month]
        boot[i] = [roc_auc_score(y, scores, sample_weight=weights) for scores in p.T]
    lo, hi = np.quantile(boot - boot[:, :1], [0.025, 0.975], axis=0)
    return pd.DataFrame(dict(model=names, annual_mean=yearly.mean(axis=0),
                             pooled=pooled, gap=pooled - pooled[0], low=lo, high=hi))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, help="Local model_data.csv. Omit for synthetic data.")
    parser.add_argument("--draws", type=int, default=100)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("draws must be positive")
    demo = args.panel is None
    df = demo_panel() if demo else pd.read_csv(args.panel)
    groups = ["combined"] if demo else list(FEATURE_SETS)
    tag = "synthetic" if demo else "replay"
    print(tag.upper(), "· AUC gaps relative to reference logistic ·", args.draws, "draws")
    with threadpool_limits(limits=2):
        tables = []
        for group in groups:
            table = summarize(predict(df, group, demo), args.draws)
            tables.append(table.assign(features=group))
            print(group, table.round(5).to_string(index=False), sep="\n")
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    pd.concat(tables).to_csv(out / f"{tag}.csv", index=False)


if __name__ == "__main__":
    main()
