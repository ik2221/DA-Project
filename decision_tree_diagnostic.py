import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report
)

SEED = 42

X_train = pd.read_csv("X_train.csv")
X_test  = pd.read_csv("X_test.csv")
y_train = pd.read_csv("y_train.csv").squeeze("columns")
y_test  = pd.read_csv("y_test.csv").squeeze("columns")

# =========================== #

# modified tree capacity
for depth, leaf in [(6, 50), (12, 10), (None, 5)]:
    clf = DecisionTreeClassifier(
        max_depth=depth, min_samples_leaf=leaf, random_state=42 # SEED
    ).fit(X_train, y_train)
    yp = clf.predict(X_test)
    cm = confusion_matrix(y_test, yp, labels=["budget","mid","luxury"])
    rec = cm.diagonal() / cm.sum(axis=1)
    print(f"depth={depth!s:>4} leaf={leaf:>3} | "
          f"acc={accuracy_score(y_test, yp):.4f} "
          f"macroF1={f1_score(y_test, yp, average='macro'):.4f} | "
          f"recall b/m/l = {rec[0]:.3f}/{rec[1]:.3f}/{rec[2]:.3f}")

# =========================== #

