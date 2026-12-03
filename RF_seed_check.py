# RF_seed_check.py
#
# Check that the Random Forest algorithm's accuracy score (~0.641) holds across
# different seed values, and not just 42.

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import pandas as pd

X_train = pd.read_csv("X_train.csv"); X_test = pd.read_csv("X_test.csv")
y_train = pd.read_csv("y_train.csv").squeeze("columns")
y_test  = pd.read_csv("y_test.csv").squeeze("columns")

accs, f1s = [], []

# Try many different seed values
for seed in [0, 1, 2, 42, 123]:
    rf = RandomForestClassifier(n_estimators=100, max_depth=None,
        min_samples_leaf=5, max_features=None, random_state=seed, n_jobs=-1
    ).fit(X_train, y_train)
    yp = rf.predict(X_test)
    accs.append(accuracy_score(y_test, yp))
    f1s.append(f1_score(y_test, yp, average="macro"))
print("acc  mean/std:", np.mean(accs).round(4), np.std(accs).round(4), accs)
print("mF1  mean/std:", np.mean(f1s).round(4),  np.std(f1s).round(4),  f1s)

