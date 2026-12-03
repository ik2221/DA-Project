import pandas as pd
import time
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report
)

X_train = pd.read_csv("X_train.csv"); X_test = pd.read_csv("X_test.csv")
y_train = pd.read_csv("y_train.csv").squeeze("columns")
y_test  = pd.read_csv("y_test.csv").squeeze("columns")

LABELS = ["budget", "mid", "luxury"]

def evaluate(name, model, Xtr, ytr, Xte, yte):
    t0 = time.perf_counter(); model.fit(Xtr, ytr); t_train = time.perf_counter() - t0
    t0 = time.perf_counter(); yp = model.predict(Xte); t_pred = time.perf_counter() - t0
    cm = confusion_matrix(yte, yp, labels=LABELS)
    rec = cm.diagonal() / cm.sum(axis=1)
    print(f"\n=== {name} ===")
    print(f"train time: {t_train:.2f}s   predict time: {t_pred:.3f}s")
    print(f"acc={accuracy_score(yte, yp):.4f}  "
          f"macroF1={f1_score(yte, yp, average='macro'):.4f}  "
          f"weightedF1={f1_score(yte, yp, average='weighted'):.4f}")
    print(f"recall b/m/l = {rec[0]:.3f}/{rec[1]:.3f}/{rec[2]:.3f}")
    print("CM (row-normalised):")
    print(pd.DataFrame(cm / cm.sum(axis=1, keepdims=True),
                       index=[f"true_{l}" for l in LABELS],
                       columns=[f"pred_{l}" for l in LABELS]).round(3))
    return {"name": name, "acc": accuracy_score(yte, yp),
            "macroF1": f1_score(yte, yp, average="macro"),
            "t_train": t_train, "t_pred": t_pred}

results = []
results.append(evaluate("DT-final (sklearn)",
    DecisionTreeClassifier(max_depth=None, min_samples_leaf=5, random_state=42),
    X_train, y_train, X_test, y_test))

results.append(evaluate("RF-100 (sklearn)",
    RandomForestClassifier(n_estimators=100, max_depth=None,
                           min_samples_leaf=5, random_state=42, n_jobs=-1),
    X_train, y_train, X_test, y_test))

print("\n--- summary ---")
print(pd.DataFrame(results).set_index("name").round(4))

# RF feature importances (sanity)
rf = RandomForestClassifier(n_estimators=100, max_depth=None,
                            min_samples_leaf=5, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
imp = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("\nRF feature importances:")
print(imp.round(4))

