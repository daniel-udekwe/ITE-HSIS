import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score

# ============================================================
# 0. File paths
# ============================================================

DATA_DIR = Path(".")

INPUT_FILE = DATA_DIR / "processed_wa23_crash_scenarios.csv"

OUTPUT_CRASH_LEVEL = DATA_DIR / "full_integration_crash_level.csv"
OUTPUT_SCENARIO = DATA_DIR / "av_performance_by_scenario.csv"
OUTPUT_CLUSTER = DATA_DIR / "av_performance_by_failure_cluster.csv"
OUTPUT_OVERALL = DATA_DIR / "av_overall_results.csv"
OUTPUT_SENSITIVITY = DATA_DIR / "av_sensitivity_results.csv"


# ============================================================
# 1. Load data
# ============================================================

df = pd.read_csv(INPUT_FILE, low_memory=False)

df = df[df["CASENO"].notna()].copy()
df = df.drop_duplicates(subset=["CASENO"]).copy()

print("\nLoaded data")
print("Total crashes:", len(df))


# ============================================================
# 2. Clean numeric variables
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
# 3. Scenario labels
# ============================================================

df["SCENARIO"] = df["SCENARIO"].fillna("other").astype(str)

print("\nObserved scenario distribution:")
print(df["SCENARIO"].value_counts())


# ============================================================
# 4. Failure-condition cluster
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
    elif len(conditions) == 1:
        return conditions[0]
    else:
        return "multi_constraint"


df["FAILURE_CLUSTER"] = df.apply(assign_failure_cluster, axis=1)


# ============================================================
# 5. ML scenario classifier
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

y = df["SCENARIO"]

print("\nFeatures used for ML:")
print(features)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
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

model_scores = []

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    model_scores.append({
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "macro_f1": f1_score(y_test, pred, average="macro"),
        "weighted_f1": f1_score(y_test, pred, average="weighted")
    })

model_scores = pd.DataFrame(model_scores).sort_values("macro_f1", ascending=False)

best_model_name = model_scores.iloc[0]["model"]
model = models[best_model_name]

print("\nModel comparison:")
print(model_scores)

print(f"\nSelected model: {best_model_name}")

test_pred = model.predict(X_test)

print("\nScenario classification report:")
print(classification_report(y_test, test_pred))

df["ML_PREDICTED_SCENARIO"] = model.predict(X)


# ============================================================
# 6. AV baseline preventability assumptions
# ============================================================

BASE_PREVENTABILITY = {
    "ADAS": {
        "rear_end": 0.50,
        "intersection_crossing": 0.12,
        "sideswipe_lane_change": 0.18,
        "lane_departure": 0.30,
        "other": 0.05,
    },
    "RULE_BASED_AV": {
        "rear_end": 0.70,
        "intersection_crossing": 0.30,
        "sideswipe_lane_change": 0.35,
        "lane_departure": 0.50,
        "other": 0.10,
    },
    "PROBABILISTIC_AV": {
        "rear_end": 0.82,
        "intersection_crossing": 0.50,
        "sideswipe_lane_change": 0.48,
        "lane_departure": 0.65,
        "other": 0.20,
    },
    "IDEAL_AV": {
        "rear_end": 0.95,
        "intersection_crossing": 0.75,
        "sideswipe_lane_change": 0.70,
        "lane_departure": 0.85,
        "other": 0.40,
    }
}

baselines = list(BASE_PREVENTABILITY.keys())


# ============================================================
# 7. Context modifier
# ============================================================

def context_modifier(row, scale=1.0):
    m = 1.0

    if row.get("IS_NIGHT", 0) == 1:
        m *= 0.85
    if row.get("ADVERSE_WEATHER", 0) == 1:
        m *= 0.75
    if row.get("WORK_ZONE", 0) == 1:
        m *= 0.65
    if row.get("SHARP_CURVE", 0) == 1:
        m *= 0.75
    if row.get("ANY_TRUCK", 0) == 1:
        m *= 0.85
    if row.get("HIGH_SPEED", 0) == 1:
        m *= 0.90
    if row.get("HIGH_AADT", 0) == 1:
        m *= 0.90

    m *= scale

    return float(np.clip(m, 0, 1))


def observed_scenario_prevention(row, baseline, scale=1.0):
    scenario = row["SCENARIO"]

    base = BASE_PREVENTABILITY[baseline].get(
        scenario,
        BASE_PREVENTABILITY[baseline]["other"]
    )

    p = base * context_modifier(row, scale=scale)

    return float(np.clip(p, 0, 1))


# ============================================================
# 8. Baseline prevention probabilities
# ============================================================

for baseline in baselines:
    df[f"P_PREVENT_{baseline}"] = df.apply(
        lambda r: observed_scenario_prevention(r, baseline, scale=1.0),
        axis=1
    )


# ============================================================
# 9. Scenario-level performance
# ============================================================

scenario_results = []

for baseline in baselines:
    temp = (
        df.groupby("SCENARIO")
        .agg(
            crashes=("CASENO", "count"),
            mean_prevent_probability=(f"P_PREVENT_{baseline}", "mean"),
            expected_prevented_crashes=(f"P_PREVENT_{baseline}", "sum"),
            fatalities=("TOT_KILL", "sum"),
            injuries=("TOT_INJ", "sum"),
        )
        .reset_index()
    )

    temp["baseline"] = baseline
    temp["percent_prevented"] = (
        temp["mean_prevent_probability"] * 100
    ).round(2)

    scenario_results.append(temp)

scenario_results = pd.concat(scenario_results, ignore_index=True)


# ============================================================
# 10. Failure-cluster performance
# ============================================================

cluster_results = []

for baseline in baselines:
    temp = (
        df.groupby("FAILURE_CLUSTER")
        .agg(
            crashes=("CASENO", "count"),
            mean_prevent_probability=(f"P_PREVENT_{baseline}", "mean"),
            expected_prevented_crashes=(f"P_PREVENT_{baseline}", "sum"),
            fatalities=("TOT_KILL", "sum"),
            injuries=("TOT_INJ", "sum"),
        )
        .reset_index()
    )

    temp["baseline"] = baseline
    temp["percent_prevented"] = (
        temp["mean_prevent_probability"] * 100
    ).round(2)

    cluster_results.append(temp)

cluster_results = pd.concat(cluster_results, ignore_index=True)


# ============================================================
# 11. Overall baseline performance
# ============================================================

overall_results = []

for baseline in baselines:
    expected_prevented = df[f"P_PREVENT_{baseline}"].sum()
    percent_prevented = expected_prevented / len(df) * 100

    expected_prevented_fatalities = (
        df[f"P_PREVENT_{baseline}"] *
        pd.to_numeric(df["TOT_KILL"], errors="coerce").fillna(0)
    ).sum()

    expected_prevented_injuries = (
        df[f"P_PREVENT_{baseline}"] *
        pd.to_numeric(df["TOT_INJ"], errors="coerce").fillna(0)
    ).sum()

    overall_results.append({
        "baseline": baseline,
        "total_crashes": len(df),
        "expected_prevented_crashes": expected_prevented,
        "percent_prevented": round(percent_prevented, 2),
        "expected_prevented_fatalities": expected_prevented_fatalities,
        "expected_prevented_injuries": expected_prevented_injuries,
    })

overall_results = pd.DataFrame(overall_results)


# ============================================================
# 12. Sensitivity analysis
# ============================================================

sensitivity_cases = {
    "pessimistic": 0.8,
    "baseline": 1.0,
    "optimistic": 1.2,
}

sensitivity_rows = []

for case_name, scale in sensitivity_cases.items():
    for baseline in baselines:

        p_col = f"P_SENS_{baseline}_{case_name}"

        df[p_col] = df.apply(
            lambda r: observed_scenario_prevention(r, baseline, scale=scale),
            axis=1
        )

        expected_prevented = df[p_col].sum()
        percent_prevented = expected_prevented / len(df) * 100

        expected_prevented_fatalities = (
            df[p_col] *
            pd.to_numeric(df["TOT_KILL"], errors="coerce").fillna(0)
        ).sum()

        expected_prevented_injuries = (
            df[p_col] *
            pd.to_numeric(df["TOT_INJ"], errors="coerce").fillna(0)
        ).sum()

        sensitivity_rows.append({
            "baseline": baseline,
            "sensitivity_case": case_name,
            "scale": scale,
            "expected_prevented_crashes": expected_prevented,
            "percent_prevented": round(percent_prevented, 2),
            "expected_prevented_fatalities": expected_prevented_fatalities,
            "expected_prevented_injuries": expected_prevented_injuries,
        })

sensitivity_results = pd.DataFrame(sensitivity_rows)


# ============================================================
# 13. Save outputs
# ============================================================

df.to_csv(OUTPUT_CRASH_LEVEL, index=False)
scenario_results.to_csv(OUTPUT_SCENARIO, index=False)
cluster_results.to_csv(OUTPUT_CLUSTER, index=False)
overall_results.to_csv(OUTPUT_OVERALL, index=False)
sensitivity_results.to_csv(OUTPUT_SENSITIVITY, index=False)


# ============================================================
# 14. Print results
# ============================================================

print("\n=== Overall AV baseline performance ===")
print(overall_results)

print("\n=== ADAS performance by scenario ===")
adas_scenario = scenario_results[
    scenario_results["baseline"] == "ADAS"
][["SCENARIO", "crashes", "percent_prevented", "expected_prevented_crashes"]]

print(adas_scenario)

print("\nADAS summary:")
for _, row in adas_scenario.iterrows():
    print(
        f"- {row['SCENARIO']}: "
        f"{row['percent_prevented']}% prevented "
        f"({row['expected_prevented_crashes']:.1f} expected crashes)"
    )

print("\n=== ADAS performance by failure cluster ===")
adas_cluster = cluster_results[
    cluster_results["baseline"] == "ADAS"
][["FAILURE_CLUSTER", "crashes", "percent_prevented", "expected_prevented_crashes"]]

print(adas_cluster)

print("\n=== Sensitivity analysis ===")
print(sensitivity_results)

print("\nDone. Files saved:")
print(OUTPUT_CRASH_LEVEL)
print(OUTPUT_SCENARIO)
print(OUTPUT_CLUSTER)
print(OUTPUT_OVERALL)
print(OUTPUT_SENSITIVITY)