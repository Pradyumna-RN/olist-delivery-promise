"""
download_data.py — fetch the Olist Brazilian E-Commerce Public Dataset CSVs.

Source: official Olist GitHub org (work-at-olist-data repository).
The same files are published on Kaggle as
"Olist Brazilian E-Commerce Public Dataset"; no account is needed here.

Run:  python src/download_data.py
"""
from __future__ import annotations

import pathlib
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE = "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/"
FILES = [
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "product_category_name_translation.csv",
]


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = RAW / name
        if target.exists() and target.stat().st_size > 0:
            print(f"skip {name} ({target.stat().st_size / 1e6:.1f} MB)")
            continue
        print(f"downloading {name} ...", flush=True)
        urllib.request.urlretrieve(BASE + name, target)
        print(f"  done {name} ({target.stat().st_size / 1e6:.1f} MB)", flush=True)
    print("all files present")


if __name__ == "__main__":
    main()
