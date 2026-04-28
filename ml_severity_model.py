import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.inspection import permutation_importance


# ============================================================
# 0. File paths
# ============================================================

DATA_DIR = Path(".")

INPUT_FILE = DATA_DIR / "processed_wa23_crash_scenarios.csv"

OUTPUT_PREDICTIONS = DATA_DIR / "wa23_ml_scenario_predictions.csv"
OUTPUT_IMPORTANCE = DATA_DIR / "wa23_ml_scenario_feature_importance.csv"
OUTPUT_MODEL_SUMMARY = DATA_DIR / "wa23_ml_scenario_model_summary.csv"
OUTPUT_FAILURE_CLUSTERS = DATA_DIR / "wa23_failure_condition_clusters.csv"


# ============================================================
# 1. Load processed data
# ============================================================

df = pd.read_csv(INPUT_FILE, low_memory=False)

df = df[df["CASENO"].notna()].copy()
df = df.drop_duplicates(subset=["CASENO"]).copy()

print("\nLoaded data")
print("Total crashes:", len(df))


# ============================================================
# 2. Clean numeric columns
# ============================================================

numeric_cols = [
    "TOT_KILL", "TOT_INJ", "NUMVEHS",
    "IS_NIGHT", "ADVERSE_WEATHER", "WORK_ZONE",
    "SHARP_CURVE", "HIGH_SPEED", "MULTIVEHICLE",
    "HIGH_AADT", "ANY_TRUCK",
    "ROAD_LANE_COUNT", "ROAD_TOTAL_AADT",
    "ROAD_SPEED_LIMIT", "ROAD_ROAD_WIDTH",
    "ROAD_RIGHT_SHOULDER_WIDTH",
    "ROAD_LEFT_SHOULDER_WIDTH",
    "CURVE_CURVE_RADIUS", "CURVE_CURVE_LENGTH",
    "GRADE_BACK", "GRADE_AHEAD"
]

for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")


# ============================================================
# 3. Define target: crash scenario type
# ============================================================

df["SCENARIO"] = df["SCENARIO"].fillna("other").astype(str)

print("\nScenario distribution:")
print(df["SCENARIO"].value_counts())


# ============================================================
# 4. Create failure-condition cluster label
# ============================================================

def assign_failure_cluster(row):
    conditions = []

    if row.get("ADVERSE_WEATHER", 0) == 1:
        conditions.append("weather")

    if row.get("IS_NIGHT", 0) == 1:
        conditions.append("night")

    if row.get("WORK_ZONE", 0) == 1:
        conditions.append("workzone")

    if row.get("SHARP_CURVE", 0) == 1:
        conditions.append("curve")

    if row.get("ANY_TRUCK", 0) == 1:
        conditions.append("truck")

    if row.get("HIGH_SPEED", 0) == 1:
        conditions.append("speed")

    if row.get("HIGH_AADT", 0) == 1:
        conditions.append("traffic")

    if len(conditions) == 0:
        return "low_complexity"

    if len(conditions) == 1:
        return conditions[0]

    return "multi_constraint"


df["FAILURE_CLUSTER"] = df.apply(assign_failure_cluster, axis=1)

print("\nFailure-condition cluster distribution:")
print(df["FAILURE_CLUSTER"].value_counts())


# ============================================================
# 5. Feature engineering
# ============================================================

df["NIGHT_WEATHER"] = df["IS_NIGHT"].fillna(0) * df["ADVERSE_WEATHER"].fillna(0)
df["CURVE_SPEED"] = df["SHARP_CURVE"].fillna(0) * df["HIGH_SPEED"].fillna(0)
df["TRUCK_HIGH_SPEED"] = df["ANY_TRUCK"].fillna(0) * df["HIGH_SPEED"].fillna(0)
df["WORKZONE_NIGHT"] = df["WORK_ZONE"].fillna(0) * df["IS_NIGHT"].fillna(0)

candidate_features = [
    "IS_NIGHT",
    "ADVERSE_WEATHER",
    "WORK_ZONE",
    "SHARP_CURVE",
    "HIGH_SPEED",
    "MULTIVEHICLE",
    "HIGH_AADT",
    "ANY_TRUCK",

    "ROAD_LANE_COUNT",
    "ROAD_TOTAL_AADT",
    "ROAD_SPEED_LIMIT",
    "ROAD_ROAD_WIDTH",
    "ROAD_RIGHT_SHOULDER_WIDTH",
    "ROAD_LEFT_SHOULDER_WIDTH",

    "CURVE_CURVE_RADIUS",
    "CURVE_CURVE_LENGTH",
    "GRADE_BACK",
    "GRADE_AHEAD",

    "NIGHT_WEATHER",
    "CURVE_SPEED",
    "TRUCK_HIGH_SPEED",
    "WORKZONE_NIGHT",
]

features = [f for f in candidate_features if f in df.columns]

X = df[features].copy()

for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors="coerce")

X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median(numeric_only=True))

print("\nFeatures used:")
print(features)


# ============================================================
# 6. Generic training function
# ============================================================

def train_classifier(X, y, target_name):
    print(f"\nTraining model for: {target_name}")

    valid_classes = y.value_counts()
    keep_classes = valid_classes[valid_classes >= 10].index

    mask = y.isin(keep_classes)
    X_model = X.loc[mask].copy()
    y_model = y.loc[mask].copy()

    print("\nClasses retained:")
    print(y_model.value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X_model,
        y_model,
        test_size=0.25,
        random_state=42,
        stratify=y_model
    )

    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=250,
            learning_rate=0.04,
            max_depth=3,
            random_state=42
        )
    }

    model_rows = []

    for model_name, model in models.items():
        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        acc = accuracy_score(y_test, pred)
        f1_macro = f1_score(y_test, pred, average="macro")
        f1_weighted = f1_score(y_test, pred, average="weighted")

        model_rows.append({
            "target": target_name,
            "model": model_name,
            "accuracy": acc,
            "macro_f1": f1_macro,
            "weighted_f1": f1_weighted
        })

    model_summary = pd.DataFrame(model_rows).sort_values(
        "macro_f1", ascending=False
    )

    best_name = model_summary.iloc[0]["model"]
    best_model = models[best_name]

    print("\nModel comparison:")
    print(model_summary)

    print(f"\nSelected model for {target_name}: {best_name}")

    pred_test = best_model.predict(X_test)

    print("\nClassification report:")
    print(classification_report(y_test, pred_test))

    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        n_repeats=20,
        random_state=42,
        n_jobs=-1
    )

    importance = pd.DataFrame({
        "target": target_name,
        "feature": X.columns,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std
    }).sort_values("importance_mean", ascending=False)

    all_pred = best_model.predict(X)
    pred_df = pd.DataFrame({
        "CASENO": df["CASENO"],
        f"OBSERVED_{target_name}": y,
        f"PREDICTED_{target_name}": all_pred
    })

    return model_summary, importance, pred_df


# ============================================================
# 7. Train scenario classifier
# ============================================================

scenario_summary, scenario_importance, scenario_predictions = train_classifier(
    X=X,
    y=df["SCENARIO"],
    target_name="SCENARIO"
)


# ============================================================
# 8. Train failure-condition cluster classifier
# ============================================================

cluster_summary, cluster_importance, cluster_predictions = train_classifier(
    X=X,
    y=df["FAILURE_CLUSTER"],
    target_name="FAILURE_CLUSTER"
)


# ============================================================
# 9. Combine outputs
# ============================================================

model_summary = pd.concat(
    [scenario_summary, cluster_summary],
    ignore_index=True
)

importance = pd.concat(
    [scenario_importance, cluster_importance],
    ignore_index=True
)

predictions = scenario_predictions.merge(
    cluster_predictions,
    on="CASENO",
    how="left"
)

failure_cluster_summary = (
    df.groupby(["SCENARIO", "FAILURE_CLUSTER"])
    .agg(
        crashes=("CASENO", "count"),
        fatalities=("TOT_KILL", "sum"),
        injuries=("TOT_INJ", "sum"),
    )
    .reset_index()
    .sort_values(["crashes"], ascending=False)
)


# ============================================================
# 10. Save outputs
# ============================================================

model_summary.to_csv(OUTPUT_MODEL_SUMMARY, index=False)
importance.to_csv(OUTPUT_IMPORTANCE, index=False)
predictions.to_csv(OUTPUT_PREDICTIONS, index=False)
failure_cluster_summary.to_csv(OUTPUT_FAILURE_CLUSTERS, index=False)


# ============================================================
# 11. Print outputs
# ============================================================

print("\nFinal model summary:")
print(model_summary)

print("\nTop feature importances:")
print(importance.groupby("target").head(10))

print("\nFailure cluster summary:")
print(failure_cluster_summary.head(20))

print("\nDone. Files saved:")
print(OUTPUT_PREDICTIONS)
print(OUTPUT_IMPORTANCE)
print(OUTPUT_MODEL_SUMMARY)
print(OUTPUT_FAILURE_CLUSTERS)