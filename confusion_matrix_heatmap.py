"""
Generate the 2x2 confusion-matrix heatmap figure for Section 6.4.
Reads X_train.csv, X_test.csv, y_train.csv, y_test.csv from CWD.
Writes fig_confusion_matrices.png (and .pdf for LaTeX).

Design:
  - 2x2 grid: rows = algorithm (DT, RF), cols = library (sklearn, Spark)
  - each panel = row-normalised confusion matrix (recall per true class)
  - SHARED colour scale (vmin=0, vmax=1) so mid-row differences are visible
  - each cell annotated with recall (top) and raw count (bottom)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
X_train = pd.read_csv("X_train.csv")
X_test  = pd.read_csv("X_test.csv")
y_train = pd.read_csv("y_train.csv").squeeze("columns")
y_test  = pd.read_csv("y_test.csv").squeeze("columns")

LABELS = ["budget", "mid", "luxury"]   # canonical order for display

def cm_row_normalised(y_true, y_pred, labels=LABELS):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    norm = cm / cm.sum(axis=1, keepdims=True)
    return cm, norm

# ----------------------------------------------------------------------
# 1. scikit-learn models (exact locked configs)
# ----------------------------------------------------------------------
sk_models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=None, min_samples_leaf=5, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=None, min_samples_leaf=5,
        max_features=None, random_state=42, n_jobs=-1),
}

cm_store = {}   # (algo, library) -> (counts, row_normalised)

for algo, clf in sk_models.items():
    clf.fit(X_train, y_train)
    yp = clf.predict(X_test)
    cm_store[(algo, "scikit-learn")] = cm_row_normalised(y_test, yp)

# ----------------------------------------------------------------------
# 2. Spark models (exact locked configs, local[2], 4g driver)
# ----------------------------------------------------------------------
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.classification import DecisionTreeClassifier as SparkDT
from pyspark.ml.classification import RandomForestClassifier as SparkRF

spark = (SparkSession.builder
         .appName("confusion-figure")
         .master("local[2]")
         .config("spark.driver.memory", "4g")
         .config("spark.driver.memoryOverhead", "1g")
         .config("spark.sql.shuffle.partitions", "4")
         .config("spark.ui.enabled", "false")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

FEATURES = list(X_train.columns)
LABEL = "tier"
train_pd = X_train.copy(); train_pd[LABEL] = y_train.values
test_pd  = X_test.copy();  test_pd[LABEL]  = y_test.values
train_sdf = spark.createDataFrame(train_pd)
test_sdf  = spark.createDataFrame(test_pd)

idx = StringIndexer(inputCol=LABEL, outputCol="label").fit(train_sdf)
idx_to_tier = {float(i): lab for i, lab in enumerate(idx.labels)}
assert idx.labels == ["budget", "luxury", "mid"], f"label order changed: {idx.labels}"

train_sdf = idx.transform(train_sdf)
test_sdf  = idx.transform(test_sdf)
asm = VectorAssembler(inputCols=FEATURES, outputCol="features")
train_sdf = asm.transform(train_sdf).select("features", "label")
test_sdf  = asm.transform(test_sdf).select("features", "label")

spark_models = {
    "Decision Tree": SparkDT(maxDepth=15, minInstancesPerNode=5, maxBins=32,
                             maxMemoryInMB=128, seed=42),
    "Random Forest": SparkRF(numTrees=100, maxDepth=15, minInstancesPerNode=5,
                             maxBins=32, maxMemoryInMB=128,
                             featureSubsetStrategy="all", seed=42),
}

for algo, model in spark_models.items():
    fitted = model.fit(train_sdf)
    preds = fitted.transform(test_sdf)
    pdf = preds.select("prediction").toPandas()["prediction"].astype(float)
    yp = pdf.map(idx_to_tier).to_numpy()
    cm_store[(algo, "Spark")] = cm_row_normalised(y_test.values, yp)

spark.stop()

# ----------------------------------------------------------------------
# 3. Figure
# ----------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
})

# Sequential, colour-blind-friendly-ish ramp (light = low recall, dark = high)
cmap = LinearSegmentedColormap.from_list(
    "recall", ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"]
)

ALGOS = ["Decision Tree", "Random Forest"]
LIBS  = ["scikit-learn", "Spark"]

fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4), constrained_layout=True)

for r, algo in enumerate(ALGOS):
    for c, lib in enumerate(LIBS):
        ax = axes[r, c]
        counts, norm = cm_store[(algo, lib)]

        im = ax.imshow(norm, cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal")

        # axes labels
        ax.set_xticks(range(3)); ax.set_yticks(range(3))
        ax.set_xticklabels(LABELS, rotation=0)
        ax.set_yticklabels(LABELS)
        ax.set_xlabel("predicted tier")
        ax.set_ylabel("true tier")
        ax.set_title(f"{algo} — {lib}")

        # annotate: recall on top, raw count below
        for i in range(3):
            for j in range(3):
                val = norm[i, j]
                cnt = counts[i, j]
                txt_color = "white" if val > 0.55 else "black"
                ax.text(j, i - 0.10, f"{val:.3f}",
                        ha="center", va="center", color=txt_color,
                        fontsize=10, fontweight="bold")
                ax.text(j, i + 0.18, f"({cnt:,})",
                        ha="center", va="center", color=txt_color,
                        fontsize=7.5)

        # thin grid between cells
        ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 3, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="minor", length=0)

# shared colour bar
cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.035, pad=0.02)
cbar.set_label("row-normalised recall")
cbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])

fig.suptitle("Confusion matrices (row-normalised; counts in parentheses)",
             fontsize=12, fontweight="bold", y=1.02)

fig.savefig("fig_confusion_matrices.png", dpi=300, bbox_inches="tight")
fig.savefig("fig_confusion_matrices.pdf", bbox_inches="tight")
print("Wrote fig_confusion_matrices.png and fig_confusion_matrices.pdf")

