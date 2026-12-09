"""
build_dataset.py — run the SQL layer and export analysis-ready tables.

Steps
-----
1. Execute sql/01_build_orders.sql   -> orders_clean (one row per order)
2. Execute sql/02_quality_checks.sql -> qc_* diagnostics
3. Execute sql/03_route_metrics.sql  -> route_metrics, monthly_delivery
4. Add modelling columns (category grouping, delay buckets) and write:
      data/processed/orders.parquet          (analysis rows, 2017-01..2018-08)
      data/processed/route_metrics.csv
      data/processed/monthly_delivery.csv
      reports/tables/*.csv                   (quality checks, funnel)

Run:  python src/build_dataset.py
"""
from __future__ import annotations

import pathlib
import sys
import time

import duckdb
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "reports" / "tables"
DB_PATH = PROCESSED / "olist.duckdb"

# Analysis window: the marketplace has a stable order flow from 2017-01 to
# 2018-08. 2016 has a few hundred orders and 2018-09 has a handful, so those
# months get their own dummies with almost no data and would not add evidence.
WINDOW_START = "2017-01"
WINDOW_END = "2018-08"

# Delay buckets used for the dose-response chart. Boundaries follow the playbook.
BUCKETS = [-10_000, -4, 0, 3, 7, 10_000]
BUCKET_LABELS = ["early 4+d", "early 0-3d or on time", "late 1-3d", "late 4-7d", "late 8d+"]


def run_sql(con: duckdb.DuckDBPyConnection, path: pathlib.Path) -> None:
    sql = path.read_text(encoding="utf-8").replace("{{RAW}}", str(RAW).replace("\\", "/"))
    # Statements are separated by semicolons; DuckDB executes multi-statement
    # strings natively, so hand the whole file over at once.
    con.execute(sql)
    print(f"  ran {path.name}")


def export(con: duckdb.DuckDBPyConnection, table: str, target: pathlib.Path) -> None:
    df = con.execute(f"SELECT * FROM {table}").df()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix == ".parquet":
        df.to_parquet(target, index=False)
    else:
        df.to_csv(target, index=False)
    print(f"  wrote {target.relative_to(ROOT)}  ({len(df):,} rows)")


def add_modelling_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["purchased_at", "order_id"]).reset_index(drop=True)
    df["weight_kg"] = df["weight_g"] / 1000.0
    df["purchase_month"] = df["purchase_month"].astype(str)

    # Group categories: top 10 by order count, everything else 'other'.
    top = df["category"].value_counts().head(10).index
    df["category_group"] = df["category"].where(df["category"].isin(top), "other")

    df["delay_bucket"] = pd.cut(
        df["delay_days"], bins=BUCKETS, labels=BUCKET_LABELS, right=True
    )

    # Integer copies for statsmodels formulas (booleans confuse patsy).
    df["is_late_i"] = df["is_late"].astype(int)
    df["low_review_i"] = df["low_review"].astype(int)

    # Log transforms used in the controlled model.
    df["log_freight"] = pd.Series(np.log1p(df["freight_value"].to_numpy()), index=df.index)
    df["log_price"] = pd.Series(np.log1p(df["item_price"].to_numpy()), index=df.index)

    # First-purchase flag per person (customer_unique_id, not customer_id).
    df["purchased_at"] = pd.to_datetime(df["purchased_at"])
    df["is_first_order"] = ~df["customer_unique_id"].duplicated()
    return df


def main() -> None:
    if not RAW.exists() or not any(RAW.glob("*.csv")):
        sys.exit("data/raw is empty — run `python src/download_data.py` first")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    if DB_PATH.exists():
        DB_PATH.unlink()  # rebuild from scratch so the numbers are reproducible

    t0 = time.time()
    con = duckdb.connect(str(DB_PATH))
    try:
        for name in ["01_build_orders.sql", "02_quality_checks.sql", "03_route_metrics.sql"]:
            run_sql(con, ROOT / "sql" / name)

        print("exporting quality checks ...")
        for table in [
            "qc_funnel",
            "qc_duplicates",
            "qc_bad_dates",
            "qc_bad_reviews",
            "qc_review_dedupe",
            "qc_review_rejects",
            "qc_nulls",
            "qc_monthly",
        ]:
            export(con, table, TABLES / f"{table}.csv")

        print("exporting analysis tables ...")
        export(con, "route_metrics", PROCESSED / "route_metrics.csv")
        export(con, "monthly_delivery", PROCESSED / "monthly_delivery.csv")

        print("building orders.parquet ...")
        df = con.execute(
            f"""
            SELECT * FROM orders_clean
            WHERE purchase_month BETWEEN '{WINDOW_START}' AND '{WINDOW_END}'
            """
        ).df()

        # Distance coverage must be reported before modelling.
        missing_distance = int(df["distance_km"].isna().sum())
        print(f"  orders: {len(df):,}")
        print(f"  missing distance_km: {missing_distance:,} "
              f"({missing_distance / len(df):.2%})")

        df = add_modelling_columns(df)
        df.to_parquet(PROCESSED / "orders.parquet", index=False)
        print(f"  wrote data/processed/orders.parquet ({len(df):,} rows)")

        # A compact KPI file the README and app both read.
        kpis = pd.DataFrame(
            [
                ("orders_analysed", len(df)),
                ("late_rate_pct", round(df["is_late"].mean() * 100, 2)),
                ("low_review_rate_late_pct", round(df.loc[df.is_late, "low_review"].mean() * 100, 2)),
                ("low_review_rate_ontime_pct", round(df.loc[~df.is_late, "low_review"].mean() * 100, 2)),
                ("mean_review_late", round(df.loc[df.is_late, "review_score"].mean(), 3)),
                ("mean_review_ontime", round(df.loc[~df.is_late, "review_score"].mean(), 3)),
                ("median_promised_days", float(df["promised_days"].median())),
                ("median_actual_days", float(df["actual_days"].median())),
                ("missing_distance_rows", missing_distance),
            ],
            columns=["metric", "value"],
        )
        kpis.to_csv(PROCESSED / "kpis.csv", index=False)
        print("  wrote data/processed/kpis.csv")
    finally:
        con.close()

    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
