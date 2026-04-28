# CA AV Collision Analysis: 2019–2024
# ---------------------------------------------------
# Input:
#   CA_AV_Collision_2019-2024.csv
#
# Outputs:
#   - cleaned analysis dataset
#   - scenario/constraint/damage summary tables
#   - chi-square tests
#   - logistic regression odds ratios
#   - manuscript-ready figures

import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
import statsmodels.formula.api as smf
from pathlib import Path


# ====================================================
# 1. File paths
# ====================================================

FILE = "CA_AV_Collision_2019-2024.csv"
OUTDIR = Path("ca_av_outputs")
OUTDIR.mkdir(exist_ok=True)


# ====================================================
# 2. Load data
# ====================================================

df = pd.read_csv(FILE)

print("=" * 60)
print("CA AV Collision Analysis")
print("=" * 60)
print("Rows:", len(df))
print("Columns:", len(df.columns))


# ====================================================
# 3. Helper functions
# ====================================================

def is_yes(x):
    """
    Converts common yes/true/1 indicators to 1.
    Everything else becomes 0.
    """
    if pd.isna(x):
        return 0

    val = str(x).strip().lower()

    yes_values = {
        "yes", "y", "1", "true", "checked", "x",
        "autonomous mode", "conventional mode"
    }

    return int(val in yes_values)


def text_contains(text, patterns):
    """
    Returns True if text contains any regex pattern.
    """
    if pd.isna(text):
        return False

    text = str(text).lower()

    return any(re.search(pattern, text) for pattern in patterns)


def safe_numeric(series):
    """
    Converts a pandas Series to numeric safely.
    """
    return pd.to_numeric(series, errors="coerce")


# ====================================================
# 4. Basic cleaning
# ====================================================

df.columns = df.columns.str.strip()

df["description"] = (
    df.get("Accident Detail Description", "")
    .fillna("")
    .astype(str)
    .str.lower()
)

binary_cols = [
    "Moving",
    "Stopped In Traffic",
    "Pedestrian Involved",
    "Bicyclist Involved",
    "Autonomous Mode",
    "Conventional Mode",
    "Narrow Roadway",
    "Parked Vehicles",
    "Intersection",
    "Struck by Others",
    "Other Party"
]

for col in binary_cols:
    if col in df.columns:
        df[col + "_bin"] = df[col].apply(is_yes)
    else:
        df[col + "_bin"] = 0

df["autonomous_mode"] = df["Autonomous Mode_bin"].astype(int)
df["conventional_mode"] = df["Conventional Mode_bin"].astype(int)


# ====================================================
# 5. Date and time cleaning
# ====================================================

if "Date Of Accident" in df.columns:
    df["date"] = pd.to_datetime(df["Date Of Accident"], errors="coerce")
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
else:
    df["date"] = pd.NaT
    df["year"] = np.nan
    df["month"] = np.nan


def convert_to_24_hour(row):
    """
    Converts Time Of Accident + AM/PM fields into 24-hour hour.
    """
    if "Time Of Accident" not in row:
        return np.nan

    t = pd.to_datetime(row.get("Time Of Accident"), errors="coerce")

    if pd.isna(t):
        return np.nan

    hour = t.hour

    is_pm = is_yes(row.get("PM", 0))
    is_am = is_yes(row.get("AM", 0))

    if is_pm and hour < 12:
        hour += 12

    if is_am and hour == 12:
        hour = 0

    return hour


df["hour_24"] = df.apply(convert_to_24_hour, axis=1)

df["night_time"] = df["hour_24"].apply(
    lambda h: int(pd.notna(h) and (h < 6 or h >= 20))
)


# ====================================================
# 6. Damage severity classification
# ====================================================

damage_order = {
    "unknown": 0,
    "none": 1,
    "minor": 2,
    "moderate": 3,
    "major": 4
}


def classify_damage(row):
    if is_yes(row.get("Damage: Major", 0)):
        return "major"
    if is_yes(row.get("Damage: Moderate", 0)):
        return "moderate"
    if is_yes(row.get("Damage: Minor", 0)):
        return "minor"
    if is_yes(row.get("Damage: None", 0)):
        return "none"
    return "unknown"


df["damage_severity"] = df.apply(classify_damage, axis=1)
df["damage_score"] = df["damage_severity"].map(damage_order)


# ====================================================
# 7. Scenario classification
# ====================================================

rear_keywords = [
    r"rear[- ]?end",
    r"rear ended",
    r"rear-ended",
    r"rear bumper",
    r"from behind",
    r"hit.*rear",
    r"struck.*rear",
    r"approaching from behind"
]

intersection_keywords = [
    r"intersection",
    r"crosswalk",
    r"traffic light",
    r"traffic signal",
    r"stop sign",
    r"red light",
    r"left turn",
    r"right turn",
    r"turning",
    r"crossing"
]

sideswipe_keywords = [
    r"sideswipe",
    r"side[- ]?swipe",
    r"lane change",
    r"changing lanes",
    r"merged",
    r"merging",
    r"adjacent lane",
    r"left side",
    r"right side"
]

ped_bike_keywords = [
    r"pedestrian",
    r"bicyclist",
    r"bicycle",
    r"bike",
    r"cyclist",
    r"scooter",
    r"scooterist"
]

lane_departure_keywords = [
    r"departed",
    r"left the roadway",
    r"ran off",
    r"roadway departure",
    r"curb",
    r"median",
    r"shoulder"
]


def classify_scenario(row):
    desc = row["description"]

    pedestrian_or_bike = (
        row.get("Pedestrian Involved_bin", 0) == 1
        or row.get("Bicyclist Involved_bin", 0) == 1
        or text_contains(desc, ped_bike_keywords)
    )

    if pedestrian_or_bike:
        return "pedestrian_bicycle"

    if text_contains(desc, rear_keywords):
        return "rear_end"

    if row.get("Intersection_bin", 0) == 1 or text_contains(desc, intersection_keywords):
        return "intersection_crossing"

    if text_contains(desc, sideswipe_keywords):
        return "sideswipe_lane_change"

    if text_contains(desc, lane_departure_keywords):
        return "lane_departure"

    return "other"


df["scenario"] = df.apply(classify_scenario, axis=1)


# ====================================================
# 8. Environmental complexity
# ====================================================

bad_weather_keywords = [
    r"rain",
    r"raining",
    r"fog",
    r"foggy",
    r"snow",
    r"snowing",
    r"wet",
    r"storm",
    r"wind",
    r"mist",
    r"cloud"
]

low_light_keywords = [
    r"dark",
    r"night",
    r"dusk",
    r"dawn",
    r"not lighted",
    r"low light"
]

df["bad_weather"] = df["description"].apply(
    lambda x: int(text_contains(x, bad_weather_keywords))
)

df["low_light_text"] = df["description"].apply(
    lambda x: int(text_contains(x, low_light_keywords))
)

df["reduced_visibility"] = (
    (df["bad_weather"] == 1)
    | (df["low_light_text"] == 1)
    | (df["night_time"] == 1)
).astype(int)


# ====================================================
# 9. Interaction complexity
# ====================================================

if "Number Of Vehicles Involved" in df.columns:
    df["num_vehicles"] = safe_numeric(df["Number Of Vehicles Involved"])
else:
    df["num_vehicles"] = np.nan

df["high_interaction"] = (
    (df["num_vehicles"] >= 3)
    | (df["Struck by Others_bin"] == 1)
    | (df["Pedestrian Involved_bin"] == 1)
    | (df["Bicyclist Involved_bin"] == 1)
    | (df["Other Party_bin"] == 1)
).astype(int)

df["interaction_level"] = pd.cut(
    df["num_vehicles"],
    bins=[0, 1, 2, 999],
    labels=["low_1_vehicle", "medium_2_vehicles", "high_3plus_vehicles"],
    include_lowest=True
)


# ====================================================
# 10. Roadway / geometric complexity
# ====================================================

df["complex_geometry"] = (
    (df["Intersection_bin"] == 1)
    | (df["Narrow Roadway_bin"] == 1)
    | (df["Parked Vehicles_bin"] == 1)
    | (df["description"].apply(lambda x: text_contains(x, intersection_keywords)) == 1)
).astype(int)


# ====================================================
# 11. Composite constraint index
# ====================================================

df["constraint_count"] = (
    df["reduced_visibility"]
    + df["high_interaction"]
    + df["complex_geometry"]
).astype(int)

df["constraint_level"] = pd.cut(
    df["constraint_count"],
    bins=[-1, 1, 2, 3],
    labels=["low_0_1", "medium_2", "high_3"]
)


# ====================================================
# 12. Summary tables
# ====================================================

scenario_table = (
    df["scenario"]
    .value_counts()
    .rename_axis("scenario")
    .reset_index(name="count")
)

scenario_table["percent"] = 100 * scenario_table["count"] / len(df)

constraint_table = (
    df["constraint_level"]
    .value_counts()
    .rename_axis("constraint_level")
    .reset_index(name="count")
)

constraint_table["percent"] = 100 * constraint_table["count"] / len(df)

scenario_constraint = (
    pd.crosstab(
        df["scenario"],
        df["constraint_level"],
        normalize="index"
    ) * 100
)

damage_constraint = (
    pd.crosstab(
        df["constraint_level"],
        df["damage_severity"],
        normalize="index"
    ) * 100
)

mode_constraint_counts = pd.crosstab(
    df["autonomous_mode"],
    df["constraint_level"]
)

mode_constraint_percent = (
    pd.crosstab(
        df["autonomous_mode"],
        df["constraint_level"],
        normalize="index"
    ) * 100
)

scenario_mode_percent = (
    pd.crosstab(
        df["scenario"],
        df["autonomous_mode"],
        normalize="index"
    ) * 100
)

print("\nScenario distribution")
print(scenario_table)

print("\nConstraint distribution")
print(constraint_table)

print("\nScenario x constraint level (%)")
print(scenario_constraint.round(2))

print("\nDamage severity x constraint level (%)")
print(damage_constraint.round(2))

print("\nAutonomous mode x constraint level counts")
print(mode_constraint_counts)

print("\nAutonomous mode x constraint level (%)")
print(mode_constraint_percent.round(2))


# ====================================================
# 13. Save summary tables
# ====================================================

scenario_table.to_csv(OUTDIR / "scenario_distribution.csv", index=False)
constraint_table.to_csv(OUTDIR / "constraint_distribution.csv", index=False)
scenario_constraint.to_csv(OUTDIR / "scenario_by_constraint_percent.csv")
damage_constraint.to_csv(OUTDIR / "damage_by_constraint_percent.csv")
mode_constraint_counts.to_csv(OUTDIR / "autonomous_mode_by_constraint_counts.csv")
mode_constraint_percent.to_csv(OUTDIR / "autonomous_mode_by_constraint_percent.csv")
scenario_mode_percent.to_csv(OUTDIR / "scenario_by_autonomous_mode_percent.csv")


# ====================================================
# 14. Chi-square tests
# ====================================================

chi_results = []

def run_chi_square(name, table):
    chi2, p, dof, expected = chi2_contingency(table)

    chi_results.append({
        "test": name,
        "chi2": chi2,
        "p_value": p,
        "dof": dof
    })

    print(f"{name}: chi2={chi2:.2f}, p={p:.4f}, dof={dof}")


print("\nChi-square tests")

run_chi_square(
    "Scenario vs constraint level",
    pd.crosstab(df["scenario"], df["constraint_level"])
)

run_chi_square(
    "Autonomous mode vs constraint level",
    pd.crosstab(df["autonomous_mode"], df["constraint_level"])
)

run_chi_square(
    "Damage severity vs constraint level",
    pd.crosstab(df["damage_severity"], df["constraint_level"])
)

chi_results_df = pd.DataFrame(chi_results)
chi_results_df.to_csv(OUTDIR / "chi_square_results.csv", index=False)


# ====================================================
# 15. Logistic regression
# ====================================================
# Research question:
# Are AV crashes in autonomous mode associated with higher operating constraints?

model_df = df.copy()

model_df["autonomous_mode"] = pd.to_numeric(
    model_df["autonomous_mode"],
    errors="coerce"
).fillna(0).astype(int)

model_df["constraint_count"] = pd.to_numeric(
    model_df["constraint_count"],
    errors="coerce"
)

model_df["reduced_visibility"] = pd.to_numeric(
    model_df["reduced_visibility"],
    errors="coerce"
).fillna(0).astype(int)

model_df["high_interaction"] = pd.to_numeric(
    model_df["high_interaction"],
    errors="coerce"
).fillna(0).astype(int)

model_df["complex_geometry"] = pd.to_numeric(
    model_df["complex_geometry"],
    errors="coerce"
).fillna(0).astype(int)

model_df["num_vehicles"] = pd.to_numeric(
    model_df["num_vehicles"],
    errors="coerce"
).fillna(0)

model_df["log_num_vehicles"] = np.log1p(model_df["num_vehicles"])

model_df = model_df.dropna(
    subset=[
        "autonomous_mode",
        "constraint_count",
        "reduced_visibility",
        "high_interaction",
        "complex_geometry",
        "log_num_vehicles"
    ]
)

try:
    logit_model = smf.logit(
        formula="autonomous_mode ~ constraint_count + log_num_vehicles",
        data=model_df
    ).fit()


    print("\nLogistic regression results")
    print(logit_model.summary())

    odds_table = pd.DataFrame({
        "odds_ratio": np.exp(logit_model.params),
        "ci_lower": np.exp(logit_model.conf_int()[0]),
        "ci_upper": np.exp(logit_model.conf_int()[1]),
        "p_value": logit_model.pvalues
    })

    print("\nOdds ratios")
    print(odds_table)

    odds_table.to_csv(OUTDIR / "logit_odds_ratios.csv")

except Exception as e:
    print("\nLogistic regression failed:")
    print(e)


# ====================================================
# 16. Optional ordinal model proxy
# ====================================================
# Simple OLS robustness check:
# Does damage score increase with constraint count?

damage_model_df = df.copy()
damage_model_df["damage_score"] = pd.to_numeric(
    damage_model_df["damage_score"],
    errors="coerce"
)

damage_model_df = damage_model_df.dropna(
    subset=["damage_score", "constraint_count"]
)

try:
    damage_model = smf.ols(
        formula="damage_score ~ constraint_count + reduced_visibility + high_interaction + complex_geometry",
        data=damage_model_df
    ).fit()

    print("\nDamage severity model")
    print(damage_model.summary())

    damage_model.params.to_csv(OUTDIR / "damage_model_coefficients.csv")

except Exception as e:
    print("\nDamage model failed:")
    print(e)


# ====================================================
# 17. Figures
# ====================================================

plt.figure(figsize=(8, 5))
plt.bar(scenario_table["scenario"], scenario_table["percent"])
plt.ylabel("Percent of AV crashes")
plt.xlabel("Scenario")
plt.title("California AV Crash Distribution by Scenario")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(OUTDIR / "scenario_distribution.png", dpi=300)
plt.close()


plt.figure(figsize=(6, 5))
plt.bar(
    constraint_table["constraint_level"].astype(str),
    constraint_table["percent"]
)
plt.ylabel("Percent of AV crashes")
plt.xlabel("Constraint level")
plt.title("AV Crashes by Multi-Constraint Level")
plt.tight_layout()
plt.savefig(OUTDIR / "constraint_distribution.png", dpi=300)
plt.close()


scenario_constraint_plot = scenario_constraint.fillna(0)

plt.figure(figsize=(9, 5))
bottom = np.zeros(len(scenario_constraint_plot))

for col in scenario_constraint_plot.columns:
    vals = scenario_constraint_plot[col].values
    plt.bar(
        scenario_constraint_plot.index,
        vals,
        bottom=bottom,
        label=str(col)
    )
    bottom += vals

plt.ylabel("Percent within scenario")
plt.xlabel("Scenario")
plt.title("Constraint Level by Crash Scenario")
plt.xticks(rotation=35, ha="right")
plt.legend(title="Constraint level")
plt.tight_layout()
plt.savefig(OUTDIR / "scenario_by_constraint_stacked.png", dpi=300)
plt.close()


damage_constraint_plot = damage_constraint.fillna(0)

plt.figure(figsize=(8, 5))
bottom = np.zeros(len(damage_constraint_plot))

for col in damage_constraint_plot.columns:
    vals = damage_constraint_plot[col].values
    plt.bar(
        damage_constraint_plot.index.astype(str),
        vals,
        bottom=bottom,
        label=str(col)
    )
    bottom += vals

plt.ylabel("Percent within constraint level")
plt.xlabel("Constraint level")
plt.title("Damage Severity by Constraint Level")
plt.legend(title="Damage severity")
plt.tight_layout()
plt.savefig(OUTDIR / "damage_by_constraint_stacked.png", dpi=300)
plt.close()


# ====================================================
# 18. Export cleaned analysis file
# ====================================================

clean_cols = [
    "date",
    "year",
    "month",
    "hour_24",
    "City",
    "County",
    "Manufacturers Name",
    "Business Name",
    "Make",
    "Model",
    "autonomous_mode",
    "conventional_mode",
    "scenario",
    "num_vehicles",
    "interaction_level",
    "reduced_visibility",
    "bad_weather",
    "night_time",
    "high_interaction",
    "complex_geometry",
    "constraint_count",
    "constraint_level",
    "damage_severity",
    "damage_score",
    "Intersection",
    "Narrow Roadway",
    "Parked Vehicles",
    "Struck by Others",
    "Latitude",
    "Longitude",
    "Accident Detail Description"
]

clean_cols = [c for c in clean_cols if c in df.columns]

df[clean_cols].to_csv(
    OUTDIR / "cleaned_av_collision_analysis_file.csv",
    index=False
)


print("\nAnalysis complete.")
print(f"Outputs saved to: {OUTDIR.resolve()}")

constraint_table.plot.bar(x="constraint_level", y="percent", legend=False)
plt.ylabel("Percent of crashes")
plt.xlabel("Constraint level")
plt.title("AV Crashes by Operational Constraint Level")
plt.tight_layout()
plt.savefig("constraint_distribution.png", dpi=300)


scenario_table.plot.bar(x="scenario", y="percent", legend=False)
plt.ylabel("Percent of crashes")
plt.xlabel("Scenario")
plt.title("AV Crash Distribution by Scenario")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig("scenario_distribution.png", dpi=300)


scenario_constraint.plot(kind="bar", stacked=True, figsize=(9,5))
plt.ylabel("Percent within scenario")
plt.xlabel("Scenario")
plt.title("Constraint Level by Crash Scenario")
plt.xticks(rotation=35, ha="right")
plt.legend(title="Constraint level")
plt.tight_layout()
plt.savefig("scenario_by_constraint_stacked.png", dpi=300)


mode_constraint_percent.T.plot(kind="bar", figsize=(7,5))
plt.ylabel("Percent within driving mode")
plt.xlabel("Constraint level")
plt.title("Constraint Distribution by Driving Mode")
plt.legend(["Conventional mode", "Autonomous mode"])
plt.tight_layout()
plt.savefig("mode_by_constraint.png", dpi=300)