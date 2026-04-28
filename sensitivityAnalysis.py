import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# 0. File paths
# ============================================================

DATA_DIR = Path(".")

INPUT_FILE = DATA_DIR / "processed_wa23_crash_scenarios.csv"

OUTPUT_RESULTS = DATA_DIR / "wa23_sensitivity_monte_carlo_results.csv"
OUTPUT_SUMMARY = DATA_DIR / "wa23_sensitivity_summary.csv"
OUTPUT_DISPLAY = DATA_DIR / "wa23_sensitivity_summary_display.csv"


# ============================================================
# 1. Load processed crash scenario data
# ============================================================

df = pd.read_csv(INPUT_FILE, low_memory=False)

df = df[df["CASENO"].notna()].copy()
df = df.drop_duplicates(subset=["CASENO"]).copy()

total_crashes = len(df)

print("\nLoaded processed crash scenarios")
print("Total crashes:", total_crashes)


# ============================================================
# 2. AV baseline assumptions
# ============================================================

BASE_PREVENTABILITY = {
    "ADAS": {
        "rear_end": 0.55,
        "lane_departure": 0.30,
        "intersection_crossing": 0.10,
        "sideswipe_lane_change": 0.20,
        "other": 0.05,
    },
    "RULE_BASED_AV": {
        "rear_end": 0.70,
        "lane_departure": 0.50,
        "intersection_crossing": 0.30,
        "sideswipe_lane_change": 0.35,
        "other": 0.10,
    },
    "PROBABILISTIC_AV": {
        "rear_end": 0.80,
        "lane_departure": 0.65,
        "intersection_crossing": 0.50,
        "sideswipe_lane_change": 0.45,
        "other": 0.20,
    },
    "IDEAL_AV": {
        "rear_end": 0.95,
        "lane_departure": 0.85,
        "intersection_crossing": 0.75,
        "sideswipe_lane_change": 0.70,
        "other": 0.40,
    },
}


# ============================================================
# 3. Context modifier with sensitivity scaling
# ============================================================

def context_modifier(row, scale=1.0):
    modifier = 1.0

    if row.get("IS_NIGHT", 0) == 1:
        modifier *= 0.85

    if row.get("ADVERSE_WEATHER", 0) == 1:
        modifier *= 0.75

    if row.get("WORK_ZONE", 0) == 1:
        modifier *= 0.65

    if row.get("SHARP_CURVE", 0) == 1:
        modifier *= 0.75

    if row.get("ANY_TRUCK", 0) == 1:
        modifier *= 0.85

    if row.get("HIGH_SPEED", 0) == 1:
        modifier *= 0.90

    if row.get("HIGH_AADT", 0) == 1:
        modifier *= 0.90

    modifier *= scale

    return float(np.clip(modifier, 0, 1))


def prevention_probability(row, baseline, scale=1.0):
    scenario = row.get("SCENARIO", "other")
    base = BASE_PREVENTABILITY[baseline].get(scenario, 0.05)
    p = base * context_modifier(row, scale)
    return float(np.clip(p, 0, 1))


# ============================================================
# 4. Monte Carlo simulation
# ============================================================

def simulate(df, baseline, scale=1.0, n_iter=1000, seed=42):
    rng = np.random.default_rng(seed)

    probs = df.apply(
        lambda r: prevention_probability(r, baseline, scale),
        axis=1
    ).to_numpy()

    fatalities = pd.to_numeric(df["TOT_KILL"], errors="coerce").fillna(0).to_numpy()
    injuries = pd.to_numeric(df["TOT_INJ"], errors="coerce").fillna(0).to_numpy()

    rows = []

    for _ in range(n_iter):
        prevented = rng.random(len(df)) < probs

        rows.append({
            "baseline": baseline,
            "scale": scale,
            "prevented_crashes": int(prevented.sum()),
            "prevented_fatalities": fatalities[prevented].sum(),
            "prevented_injuries": injuries[prevented].sum(),
        })

    return pd.DataFrame(rows)


# ============================================================
# 5. Run sensitivity analysis
# ============================================================

scales = {
    "pessimistic": 0.8,
    "baseline": 1.0,
    "optimistic": 1.2,
}

all_results = []

for scenario_name, scale in scales.items():
    for baseline in BASE_PREVENTABILITY.keys():

        print(f"Running {baseline} | {scenario_name} | scale={scale}")

        temp = simulate(
            df=df,
            baseline=baseline,
            scale=scale,
            n_iter=1000,
            seed=42
        )

        temp["sensitivity_case"] = scenario_name
        all_results.append(temp)

results = pd.concat(all_results, ignore_index=True)


# ============================================================
# 6. Summarize sensitivity results
# ============================================================

summary = (
    results.groupby(["baseline", "sensitivity_case", "scale"])
    .agg(
        mean_prevented_crashes=("prevented_crashes", "mean"),
        lower_95_crashes=("prevented_crashes", lambda x: np.percentile(x, 2.5)),
        upper_95_crashes=("prevented_crashes", lambda x: np.percentile(x, 97.5)),
        mean_prevented_fatalities=("prevented_fatalities", "mean"),
        mean_prevented_injuries=("prevented_injuries", "mean"),
    )
    .reset_index()
)

summary["percent_prevented"] = (
    summary["mean_prevented_crashes"] / total_crashes * 100
).round(2)

summary = summary.sort_values(["baseline", "scale"]).reset_index(drop=True)


# ============================================================
# 7. Create display version with percentage signs
# ============================================================

summary_display = summary.copy()
summary_display["percent_prevented"] = summary_display["percent_prevented"].map(
    lambda x: f"{x:.2f}%"
)


# ============================================================
# 8. Save outputs
# ============================================================

results.to_csv(OUTPUT_RESULTS, index=False)
summary.to_csv(OUTPUT_SUMMARY, index=False)
summary_display.to_csv(OUTPUT_DISPLAY, index=False)


# ============================================================
# 9. Print results
# ============================================================

print("\nSensitivity summary:")
print(summary_display)

print("\nDone. Files saved:")
print(OUTPUT_RESULTS)
print(OUTPUT_SUMMARY)
print(OUTPUT_DISPLAY)