import numpy as np
import pandas as pd
from pathlib import Path
from prepare_data import RATIO_FEATURES, PRICE_FEATURES

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# Universe-specific mismatch and duplicate share-class exclusions.
DROP_PERMNO = {
    88409: "Merriman Holdings (MERR) - micro-cap, ticker mismatch",
    82621: "Milestone Scientific (MLSS) - micro-cap, ticker mismatch",
    26607: "Biglari Holdings (BH) - small-cap, ticker mismatch",
    14029: "LIN Media (LIN) - not Linde plc",
    39693: "Barnes Group (B) - ticker mismatch",
    17778: "Berkshire Hathaway class A - duplicate of class B (83443)",
}

TEST_START = pd.Period("2024-01", "M")
TEST_END = pd.Period("2025-11", "M")

crsp = pd.read_csv(DATA / "CRSP.csv", low_memory=False)
crsp["ym"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M")
crsp = crsp[~crsp["PERMNO"].isin(DROP_PERMNO)]

crsp = crsp.drop_duplicates(["PERMNO", "ym"]).sort_values(["PERMNO", "ym"])
crsp = crsp[["PERMNO", "ym", "Ticker", "SICCD", "MthRet", "MthCap"]].reset_index(drop=True)

def add_price_features(g):
    g = g.sort_values("ym").copy()

    # Reindex gaps so a shift always refers to the next calendar month.
    full = pd.period_range(g["ym"].min(), g["ym"].max(), freq="M")
    g = g.set_index("ym").reindex(full)
    g.index.name = "ym"
    r = g["MthRet"]
    g["ret_1m"] = r
    g["mom_12"] = (1 + r).shift(1).rolling(11, min_periods=11).apply(np.prod, raw=True) - 1
    g["vol_12"] = r.rolling(12, min_periods=12).std()
    g["log_mcap"] = np.log(g["MthCap"])

    g["ret_next"] = r.shift(-1)
    return g.reset_index()

crsp = pd.concat(
    [add_price_features(g.drop(columns="PERMNO")).assign(PERMNO=p)
     for p, g in crsp.groupby("PERMNO")],
    ignore_index=True)

ff = pd.read_csv(DATA / "FF5_Momentum.csv")
ff["ym"] = pd.to_datetime(ff["dateff"]).dt.to_period("M")
rf_next = ff[["ym", "rf"]].copy()
rf_next["ym"] = rf_next["ym"] - 1
rf_next = rf_next.rename(columns={"rf": "rf_next"})

ratios = pd.read_csv(DATA / "Financial_Ratios_Suite.csv", low_memory=False)
ratios = ratios[~ratios["permno"].isin(DROP_PERMNO)]
# Align on public availability, not fiscal quarter end.
ratios["ym"] = pd.to_datetime(ratios["public_date"]).dt.to_period("M")

ratios["divyield"] = pd.to_numeric(
    ratios["divyield"].astype(str).str.rstrip("%"), errors="coerce") / 100

ratios = (ratios.rename(columns={"permno": "PERMNO"})
                .drop_duplicates(["PERMNO", "ym"], keep="last")
                [["PERMNO", "ym"] + RATIO_FEATURES])

panel = ratios.merge(crsp, on=["PERMNO", "ym"], how="inner")
panel = panel.merge(rf_next, on="ym", how="left")
panel["exret_next"] = panel["ret_next"] - panel["rf_next"]

has_feat = panel[RATIO_FEATURES].notna().any(axis=1)
panel = panel[has_feat].copy()
panel = panel[panel["exret_next"].notna()].copy()

# Compute the threshold inside the eligible cross-section each month.
panel["median_exret"] = panel.groupby("ym")["exret_next"].transform("median")
panel["y"] = (panel["exret_next"] > panel["median_exret"]).astype(int)

panel["split"] = np.where(panel["ym"] < TEST_START, "dev", "test")
panel = panel[panel["ym"].between(pd.Period("2010-01", "M"), TEST_END)].copy()
panel["year"] = panel["ym"].dt.year

out_cols = (["PERMNO", "ym", "year", "split", "y", "exret_next", "Ticker", "SICCD"]
            + RATIO_FEATURES + PRICE_FEATURES)
panel = panel[out_cols].sort_values(["ym", "PERMNO"]).reset_index(drop=True)
panel["ym"] = panel["ym"].astype(str)
panel.to_csv(OUT / "model_data.csv", index=False)

print(f"Saved {len(panel):,} rows across {panel.PERMNO.nunique()} securities.")
