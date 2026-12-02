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

# Shallow tree: depth cap keeps it interpretable and fast, avoids memorising noise
clf = DecisionTreeClassifier(
    max_depth=6,
    min_samples_leaf=50,
    random_state=SEED,
)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

print("Accuracy:", f"{accuracy_score(y_test, y_pred):.4f}")
print("Macro F1:", f"{f1_score(y_test, y_pred, average='macro'):.4f}")
print("Weighted F1:", f"{f1_score(y_test, y_pred, average='weighted'):.4f}")

LABELS = ["budget", "mid", "luxury"]
cm = confusion_matrix(y_test, y_pred, labels=LABELS)
cm_df = pd.DataFrame(cm, index=[f"true_{l}" for l in LABELS],
                         columns=[f"pred_{l}" for l in LABELS])
print("\nConfusion matrix (counts):")
print(cm_df)

print("\nConfusion matrix (row-normalised = recall per class):")
print(cm_df.div(cm_df.sum(axis=1), axis=0).round(3))

print("\nClassification report:")
print(classification_report(y_test, y_pred, labels=LABELS, digits=3))

# Feature importances (sanity: which columns the tree actually uses)
imp = pd.Series(clf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("\nFeature importances:")
print(imp.round(4))
