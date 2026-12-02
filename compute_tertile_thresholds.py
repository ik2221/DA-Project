import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

SEED = 42
CSV_PATH  = "uk_dataset.csv"
OUT_TRAIN = "train_labeled.csv"
OUT_TEST  = "test_labeled.csv"

# --- load & minimal cleaning (keep this boring) ---
df = pd.read_csv(CSV_PATH)
df = df.dropna(subset=["price", "property_type"])

# Residential plausibility: keep all types, but exclude the commercial tail
# (Other-type transactions above 5M are distribution parks / retail centres)
df = df[~((df["property_type"] == "O") & (df["price"] > 5_000_000))]

# Price Head/Tail Filter: drop listings with
# extreme price values as non-market sales
df = df[(df["price"] >= 1_000) & (df["price"] <= 20_000_000)].copy()

# --- split FIRST (before any threshold is computed) ---
train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=SEED,
    stratify=df["property_type"],   # proxy stratify key; label doesn't exist yet
)

# --- thresholds from TRAIN ONLY ---
q33, q67 = np.percentile(train_df["price"], [33.33, 66.67])
print(f"Train tertile cut points: q33=£{q33:,.0f}  q67=£{q67:,.0f}")

def assign_tier(prices):
    # right-closed bins: budget <= q33 < mid <= q67 < luxury
    return pd.cut(
        prices,
        bins=[-np.inf, q33, q67, np.inf],
        labels=["budget", "mid", "luxury"],
        right=True,
    )

train_df["tier"] = assign_tier(train_df["price"])
test_df["tier"]  = assign_tier(test_df["price"])

# --- sanity checks ---
print("\nTrain tier counts:\n", train_df["tier"].value_counts().sort_index())
print("\nTest tier counts:\n",  test_df["tier"].value_counts().sort_index())
print("\nAny NaN tiers?",
      train_df["tier"].isna().sum(), test_df["tier"].isna().sum())
print("\nPrice range per tier (train):")
print(train_df.groupby("tier", observed=True)["price"]
      .agg(["min", "max", "count"]))

train_df.to_csv(OUT_TRAIN, index=False)
test_df.to_csv(OUT_TEST,  index=False)
print(f"\nWrote {OUT_TRAIN} ({len(train_df)}) and {OUT_TEST} ({len(test_df)})")

