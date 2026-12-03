import pandas as pd, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

X_train = pd.read_csv("X_train.csv"); X_test = pd.read_csv("X_test.csv")
y_train = pd.read_csv("y_train.csv").squeeze("columns")
y_test  = pd.read_csv("y_test.csv").squeeze("columns")
LABELS = ["budget","mid","luxury"]

for mf in ["sqrt", "log2", 0.5, None]:
    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=None, min_samples_leaf=5,
        max_features=mf, random_state=42, n_jobs=-1,
    ).fit(X_train, y_train)
    t_train = time.perf_counter() - t0
    yp = rf.predict(X_test)
    cm = confusion_matrix(y_test, yp, labels=LABELS)
    rec = cm.diagonal() / cm.sum(axis=1)
    print(f"max_features={str(mf):>5} | "
          f"acc={accuracy_score(y_test, yp):.4f} "
          f"macroF1={f1_score(y_test, yp, average='macro'):.4f} | "
          f"recall b/m/l={rec[0]:.3f}/{rec[1]:.3f}/{rec[2]:.3f} | "
          f"t_train={t_train:.2f}s")

