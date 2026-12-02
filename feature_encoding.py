import pandas as pd
import numpy as np

TRAIN_IN = "train_labeled.csv"
TEST_IN  = "test_labeled.csv"

X_TRAIN_OUT = "X_train.csv"
X_TEST_OUT  = "X_test.csv"
Y_TRAIN_OUT = "y_train.csv"
Y_TEST_OUT  = "y_test.csv"

# --- load ---
train = pd.read_csv(TRAIN_IN)
test  = pd.read_csv(TEST_IN)

# --- sanity: same schema, no missing labels ---
assert list(train.columns) == list(test.columns), "train/test schemas differ"
assert train["tier"].notna().all() and test["tier"].notna().all()

# --- 1. property_type -> one-hot (5 levels: D,S,T,F,O) ---
PTYPES = ["D", "S", "T", "F", "O"]
for df in (train, test):
    for pt in PTYPES:
        df[f"ptype_{pt}"] = (df["property_type"] == pt).astype(np.int8)

# --- 2. new_build: Y/N -> 1/0 ; freehold: F/L -> 1/0 ---
# (verify exact strings in your file; sample shows Y/N and F/L)
for df in (train, test):
    df["new_build_i"] = df["new_build"].map({"Y": 1, "N": 0}).astype(np.int8)
    df["freehold_i"]  = df["freehold"].map({"F": 1, "L": 0}).astype(np.int8)

assert train[["new_build_i", "freehold_i"]].notna().all().all(), "unmapped Y/N or F/L"
assert test[["new_build_i",  "freehold_i"]].notna().all().all(),  "unmapped Y/N or F/L"

# --- 3. date -> year, month (drop raw date) ---
for df in (train, test):
    d = pd.to_datetime(df["date"], errors="coerce")
    df["year"]  = d.dt.year.astype("Int16")
    df["month"] = d.dt.month.astype("Int8")

assert train[["year", "month"]].notna().all().all(), "unparseable dates in train"
assert test[["year",  "month"]].notna().all().all(),  "unparseable dates in test"

# --- 4. geography: frequency-encode district (fit on TRAIN only) ---
# Full postcodes are too sparse (median freq = 1); district is coarse enough to repeat.
dist_freq = train["district"].value_counts()
train["district_freq"] = train["district"].map(dist_freq).fillna(0).astype("int32")
test["district_freq"]  = test["district"].map(dist_freq).fillna(0).astype("int32")

# report unseen-district rate on test (should be tiny, not 75%)
unseen = (test["district_freq"] == 0).mean()
print(f"Unseen districts in test: {unseen:.3%}")
assert unseen < 0.05, "too many unseen districts — investigate cardinality"

# --- 5. assemble feature matrix (identical columns, identical order) ---
FEATURES = (
    [f"ptype_{pt}" for pt in PTYPES]
    + ["new_build_i", "freehold_i", "year", "month", "district_freq"]
)

X_train = train[FEATURES].copy()
X_test  = test[FEATURES].copy()
y_train = train["tier"].copy()
y_test  = test["tier"].copy()

# --- 6. checks ---
assert list(X_train.columns) == list(X_test.columns)
assert X_train.notna().all().all() and X_test.notna().all().all()
assert set(y_train.unique()) == {"budget", "mid", "luxury"}
assert set(y_test.unique())  == {"budget", "mid", "luxury"}
assert len(X_train) == len(y_train) and len(X_test) == len(y_test)

# --- 7. write ---
X_train.to_csv(X_TRAIN_OUT, index=False)
X_test.to_csv(X_TEST_OUT,  index=False)
y_train.to_csv(Y_TRAIN_OUT, index=False)
y_test.to_csv(Y_TEST_OUT,  index=False)

# --- 8. report ---
print("Features:", FEATURES)
print(f"\nX_train: {X_train.shape}   X_test: {X_test.shape}")
print("\nDtypes:")
print(X_train.dtypes)
print("\n")
print("district_freq summary (train):")
print(X_train["district_freq"].describe())
print("\n")
print("district_freq zero-rate (test) — unseen districts:",
      f"{(X_test['district_freq'] == 0).mean():.3%}")
print("\ny_train counts:\n", y_train.value_counts().sort_index())
print("\ny_test  counts:\n", y_test.value_counts().sort_index())
print("\nWrote:", X_TRAIN_OUT, X_TEST_OUT, Y_TRAIN_OUT, Y_TEST_OUT)

