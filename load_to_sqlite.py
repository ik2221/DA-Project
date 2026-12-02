#! /usr/bin/env python3

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

# Pandas is needed to process CSV data with different data type columns
# Simply importing the CSV into SQLite would make all columns be 'TEXT'
import pandas as pd

# ---------- Data loading routine ---------- #

# configuration parameters
csv_path = "uk_dataset.csv"
db_out_path = "uk_data.db"
table_name = "listings"

# mapping some columns from TEXT to INTEGER
BOOL_MAP = {
    "new_build": {"Y": 1, "N": 0},
    "freehold":  {"F": 1, "L": 0},
}

def load() -> None:
    """Main data loading routine"""

    # load with pandas -- read everything as TEXT first
    df = pd.read_csv(csv_path, dtype=str)

    # load "price" column as INTEGER
    df["price"] = df["price"].astype("Int64")

    # mapping columns...
    for col, mapping in BOOL_MAP.items():
        df[col] = df[col].str.strip().str.upper().map(mapping).astype("Int64")

    # ==== load into SQLite ====
    # --------------------------
    with sqlite3.connect(db_out_path) as conn:
        df.to_sql(table_name, conn, if_exists='replace', index=False)

    print(f"Inserted {len(df):,} rows into `{table_name}` in {db_out_path}")
    print("ok.")

# ---------- Main routine ---------- #

def main():
    load()

if __name__ == "__main__":
    main()

