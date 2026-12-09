#! /usr/bin/env python3

import time, pandas as pd
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.classification import DecisionTreeClassifier, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# --- time Spark startup separately ---
t0 = time.perf_counter()
spark = (SparkSession.builder
         .appName("price-tier-rq2")
         .master("local[2]") # restrict PySpark to 2 CPU cores; not local[*]
         .config("spark.driver.memory", "4g")
         .config("spark.driver.memoryOverhead", "1g")
         .config("spark.sql.shuffle.partitions", "4")
         .config("spark.ui.enabled", "false")
         .getOrCreate())

# -------------------------------------- #
# Set PySpark logging level
# Possible values:
#   ALL, DEBUG, ERROR, FATAL, INFO, OFF, TRACE, WARN

spark.sparkContext.setLogLevel("ERROR")
# -------------------------------------- #

t_startup = time.perf_counter() - t0
print(f"SparkSession startup: {t_startup:.2f}s")

# --- load via pandas, hand to Spark (avoids CSV-schema inference noise) ---
X_train_pd = pd.read_csv("X_train.csv")
X_test_pd  = pd.read_csv("X_test.csv")
y_train_pd = pd.read_csv("y_train.csv").squeeze("columns")
y_test_pd  = pd.read_csv("y_test.csv").squeeze("columns")

FEATURES = list(X_train_pd.columns) # same 10, same order
LABEL = "tier"

train_pd = X_train_pd.copy(); train_pd[LABEL] = y_train_pd.values
test_pd  = X_test_pd.copy();  test_pd[LABEL]  = y_test_pd.values

train_sdf = spark.createDataFrame(train_pd)
test_sdf  = spark.createDataFrame(test_pd)

# string label -> index (Spark needs numeric label); keep mapping for reporting
idx = StringIndexer(inputCol=LABEL, outputCol="label").fit(train_sdf)
train_sdf = idx.transform(train_sdf)
test_sdf  = idx.transform(test_sdf)

# ---- print idx labels ----
print("---- IDX Labels ----")
for i, label_name in enumerate(idx.labels):
    print(f"Label {i} is: {label_name}")
# --------------------------

assembler = VectorAssembler(inputCols=FEATURES, outputCol="features")
train_sdf = assembler.transform(train_sdf).select("features", "label")
test_sdf  = assembler.transform(test_sdf).select("features", "label")

ev = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")

def run(name, model):
    t0 = time.perf_counter(); fitted = model.fit(train_sdf)
    t_train = time.perf_counter() - t0
    t0 = time.perf_counter(); preds = fitted.transform(test_sdf)
    t_pred = time.perf_counter() - t0
    acc  = ev.evaluate(preds, {ev.metricName: "accuracy"})
    mf1  = ev.evaluate(preds, {ev.metricName: "f1"}) # Note: this is Weighted F1 in Spark
    print(f"\n=== {name} ===")
    print(f"train {t_train:.2f}s  predict {t_pred:.2f}s  "
          f"acc={acc:.4f}  weightedF1={mf1:.4f}")

    # per-class recall from confusion matrix
    cm = preds.groupBy("label", "prediction").count().toPandas()
    print(cm.sort_values(["label", "prediction"]).to_string(index=False))
    return {"name": name, "acc": acc, "weightedF1": mf1,
            "t_train": t_train, "t_pred": t_pred}

results = []

# 1. Build the DT-32 model
dt32_model = DecisionTreeClassifier(
    maxDepth=15,
    minInstancesPerNode=5,
    maxBins=32,
    maxMemoryInMB=128,
    seed=42,
)

# 2. Build the RF-100 model
rf100_model = RandomForestClassifier(
    numTrees=100,
    maxDepth=15,
    minInstancesPerNode=5,
    maxBins=32,
    maxMemoryInMB=128,
    featureSubsetStrategy="all",
    seed=42,
)

# 3. Build the DT-128 model
dt128_model = DecisionTreeClassifier(
    maxDepth=15,
    minInstancesPerNode=5,
    maxBins=128,
    maxMemoryInMB=256,
    seed=42,
)

# ---- Run all models ----
results.append(run("DT-32", dt32_model))
results.append(run("RF-100", rf100_model))
results.append(run("DT-128", dt128_model))

# --- Print Spark RF params ---
print("\n")
print("RF Bootstrap Flag:   ", rf100_model.getBootstrap())
print("RF Subsampling Rate: ", rf100_model.getSubsamplingRate())
print("\n")

# --- Print the summary ---
print("\n--- Spark summary ---")
print(pd.DataFrame(results).set_index("name").round(4))
print(f"\n(Session startup, excluded from train times: {t_startup:.2f}s)")
spark.stop()

