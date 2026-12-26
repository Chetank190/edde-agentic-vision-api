"""Bench reports: one row per (sheet, reader[, field]) -> ``report.xlsx`` with a summary sheet."""

import os
from typing import Dict, List

import pandas as pd


def summarize_fields(rows: List[dict]) -> pd.DataFrame:
    """Per reader and field: labelled, right, accuracy; per reader: CAD, CAD per sheet."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    lab = df[df["right"].notna()]
    out = (lab.groupby(["reader", "field"])
           .agg(labelled=("right", "size"), right=("right", lambda s: int(s.astype(bool).sum())))
           .reset_index())
    out["accuracy"] = (out["right"] / out["labelled"]).round(3)
    cost = (df.drop_duplicates(["reader", "uid"]).groupby("reader")
            .agg(sheets=("uid", "nunique"), cad=("cad", "sum")).reset_index())
    cost["cad_per_sheet"] = (cost["cad"] / cost["sheets"]).round(5)
    return out.merge(cost, on="reader", how="left")


def write_report(path: str, sheets: Dict[str, pd.DataFrame]) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with pd.ExcelWriter(path) as xw:
        for name, df in sheets.items():
            (df if isinstance(df, pd.DataFrame) else pd.DataFrame(df)).to_excel(
                xw, sheet_name=name[:31], index=False)
    return path


def print_table(df: pd.DataFrame) -> None:
    if df is None or df.empty:
        print("(nothing scored)")
        return
    with pd.option_context("display.max_rows", 200, "display.width", 200):
        print(df.to_string(index=False))
