import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import ROOT, FEATURE_SETS, Preprocessor, demo_panel, expanding_folds, predict, summarize


class ValidationTests(unittest.TestCase):
    def test_features_and_splits(self):
        self.assertEqual([len(cols) for cols in FEATURE_SETS.values()], [66, 4, 70])
        self.assertFalse({"y", "exret_next"} & set(FEATURE_SETS["combined"]))
        df = demo_panel()
        for year, tr, va in expanding_folds(df):
            self.assertEqual(df.year.iloc[tr].max(), year - 1)
            self.assertTrue(df.year.iloc[va].eq(year).all())

    def test_train_only(self):
        obj = Preprocessor().fit(pd.DataFrame({"x": np.arange(101)}))
        out = obj.transform(pd.DataFrame({"x": [-1e6, np.nan, 1e6]}))
        np.testing.assert_allclose(out.x, [1, 50, 99])

    def test_paired_draws(self):
        df = demo_panel()
        df["tree"] = df["rf"] = df["gb"] = df["logitref"] = np.arange(len(df))
        out = summarize(df, 10)
        np.testing.assert_allclose(out[["gap", "low", "high"]], 0)

    def test_no_test_predictions(self):
        df = demo_panel()
        heldout = df.iloc[:4].assign(split="test", year=2024, ym="2024-01")
        out = predict(pd.concat([df, heldout], ignore_index=True), "combined", demo=True)
        self.assertEqual(out.ym.nunique(), 96)
        self.assertEqual(len(out), 96 * 20)
        self.assertFalse(out.duplicated(["ym", "PERMNO"]).any())

    def test_archive_arithmetic(self):
        r = pd.read_csv(ROOT / "results/nonlinearity_auc_bootstrap.csv")
        self.assertEqual(len(r), 9)
        np.testing.assert_allclose(r.auc_model - r.auc_logit, r.auc_difference)
        self.assertTrue(((r["ci_2.5"] < 0) & (r["ci_97.5"] > 0)).all())
