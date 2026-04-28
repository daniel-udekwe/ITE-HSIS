import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# 0. File paths
# ============================================================

DATA_DIR = Path(".")

CRASH_FILE = DATA_DIR / "wa23crash.csv"
CURVE_FILE = DATA_DIR / "wa23curve.csv"
GRADE_FILE = DATA_DIR / "wa23grade.csv"
ROAD_FILE = DATA_DIR / "wa23road.csv"
UNIT_FILE = DATA_DIR / "wa23unit.csv"


# ============================================================
# 1. Load data
# ============================================================

crash = pd.read_csv(CRASH_FILE, low_memory=False)
curve = pd.read_csv(CURVE_FILE, low_memory=False)
grade = pd.read_csv(GRADE_FILE, low_memory=False)
road = pd.read_csv(ROAD_FILE, low_memory=False)
unit = pd.read_csv(UNIT_FILE, low_memory=False)


# ============================================================
# 2. Clean column names
# ============================================================

def clean_cols(df):
    df.columns = (
        df.columns
        .str.strip()
        .str.upper()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
        .str.replace(".", "_", regex=False)
        .str.replace("__", "_", regex=False)
        .str.strip("_")
    )
    return df


crash = clean_cols(crash)
curve = clean_cols(curve)
grade = clean_cols(grade)
road = clean_cols(road)
unit = clean_cols(unit)


# ============================================================
# 3. Rename possible alternative columns
# ============================================================

rename_map = {
    "MP": "MILEPOST",
    "MILE_POST": "MILEPOST",
    "MI_POST": "MILEPOST",
    "ROUTEID": "ROUTE_ID",
    "ROUTE": "ROUTE_ID",
}

for data in [crash, curve, grade, road, unit]:
    data.rename(
        columns={k: v for k, v in rename_map.items() if k in data.columns},
        inplace=True,
    )


# ============================================================
# 4. Convert numeric columns
# ============================================================

def clean_numeric(df, cols):
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


for data in [crash, curve, grade, road, unit]:
    if "ROUTE_ID" in data.columns:
        data["ROUTE_ID"] = data["ROUTE_ID"].astype(str).str.strip()

crash = clean_numeric(
    crash,
    [
        "CASENO", "MILEPOST", "TOT_KILL", "TOT_INJ", "NUMVEHS",
        "NO_PEDS", "ACCYR", "MONTH", "TIME"
    ],
)

unit = clean_numeric(
    unit,
    [
        "CASENO", "UNITNO", "SPDLIMIT", "VEH_SEV",
        "DRV_INJ", "CMAXLES", "COM_GWR"
    ],
)

curve = clean_numeric(
    curve,
    [
        "MILEPOST", "BEGMP", "ENDMP", "CURVE_LENGTH",
        "CURVE_RADIUS", "CURVE_CENTRAL_ANGLE",
        "SUPER_ELEVATION", "SHAPE_LENGTH"
    ],
)

grade = clean_numeric(
    grade,
    [
        "MILEPOST", "F_GRADE_BACK", "F_GRADE_AHEAD",
        "F__GRADE_BACK", "F__GRADE_AHEAD"
    ],
)

road = clean_numeric(
    road,
    [
        "BEGMP", "ENDMP", "LANE_COUNT", "MEDIAN_WIDTH",
        "ROAD_WIDTH", "RIGHT_SHOULDER_WIDTH",
        "LEFT_SHOULDER_WIDTH", "SPECIAL_USE_LANE_WIDTH",
        "SPEED_LIMIT", "TOTAL_AADT", "SHAPE_LENGTH"
    ],
)


# ============================================================
# 5. Check required columns
# ============================================================

required_crash_cols = ["CASENO", "ROUTE_ID", "MILEPOST"]
missing = [c for c in required_crash_cols if c not in crash.columns]

if missing:
    print("Available crash columns:")
    print(crash.columns.tolist())
    raise ValueError(f"Missing required crash columns: {missing}")


# ============================================================
# 6. Helper functions
# ============================================================

def mode_or_nan(x):
    x = x.dropna()
    if x.empty:
        return np.nan
    m = x.mode()
    return m.iloc[0] if not m.empty else np.nan


def safe_nanmax(x):
    x = pd.to_numeric(x, errors="coerce")
    return x.max() if x.notna().any() else np.nan


# ============================================================
# 7. Aggregate unit-level data to crash level
# ============================================================

unit_agg = (
    unit.groupby("CASENO")
    .agg(
        UNIT_COUNT=("UNITNO", "count"),
        ANY_TRUCK=("VEHTYPE", lambda x: int(
            x.astype(str)
            .str.contains("TRUCK|TRACTOR|SEMI|COM|COMMERCIAL", case=False, na=False)
            .any()
        )),
        MAX_SPDLIMIT=("SPDLIMIT", safe_nanmax),
        VEH_SEV_MAX=("VEH_SEV", safe_nanmax),
        EVENT1_MODE=("EVENT1", mode_or_nan),
        EVENT2_MODE=("EVENT2", mode_or_nan),
        EVENT3_MODE=("EVENT3", mode_or_nan),
        EVENT4_MODE=("EVENT4", mode_or_nan),
        VEH_TYPE_MODE=("VEHTYPE", mode_or_nan),
        TRF_CNTL_MODE=("TRF_CNTL", mode_or_nan),
        ANY_DRIVER_INJ=("DRV_INJ", lambda x: int(
            pd.to_numeric(x, errors="coerce").fillna(0).sum() > 0
        )),
    )
    .reset_index()
)

df = crash.merge(unit_agg, on="CASENO", how="left")


# ============================================================
# 8. Interval join for road and curve data
# ============================================================

def interval_join(base, seg, prefix):
    required = ["ROUTE_ID", "BEGMP", "ENDMP"]
    missing = [c for c in required if c not in seg.columns]

    if missing:
        print(f"Available columns in {prefix} file:")
        print(seg.columns.tolist())
        raise ValueError(f"Missing required segment columns for {prefix}: {missing}")

    seg = seg.copy()
    seg_cols = [c for c in seg.columns if c not in ["ROUTE_ID", "BEGMP", "ENDMP"]]

    matched_rows = []

    for _, row in base.iterrows():
        route = row["ROUTE_ID"]
        mp = row["MILEPOST"]

        if pd.isna(route) or pd.isna(mp):
            matched_rows.append(pd.Series({prefix + c: np.nan for c in seg_cols}))
            continue

        match = seg[
            (seg["ROUTE_ID"] == str(route)) &
            (seg["BEGMP"] <= mp) &
            (seg["ENDMP"] >= mp)
        ]

        if len(match) > 0:
            matched_rows.append(match.iloc[0][seg_cols].add_prefix(prefix))
        else:
            matched_rows.append(pd.Series({prefix + c: np.nan for c in seg_cols}))

    matched = pd.DataFrame(matched_rows).reset_index(drop=True)
    return pd.concat([base.reset_index(drop=True), matched], axis=1)


df = interval_join(df, road, "ROAD_")
df = interval_join(df, curve, "CURVE_")


# ============================================================
# 9. Join grade data by nearest ROUTE_ID and MILEPOST
# No merge_asof is used here.
# ============================================================

df["GRADE_MILEPOST"] = np.nan
df["GRADE_BACK"] = np.nan
df["GRADE_AHEAD"] = np.nan

grade_back_col = None
grade_ahead_col = None

if "F__GRADE_BACK" in grade.columns:
    grade_back_col = "F__GRADE_BACK"
elif "F_GRADE_BACK" in grade.columns:
    grade_back_col = "F_GRADE_BACK"

if "F__GRADE_AHEAD" in grade.columns:
    grade_ahead_col = "F__GRADE_AHEAD"
elif "F_GRADE_AHEAD" in grade.columns:
    grade_ahead_col = "F_GRADE_AHEAD"

if grade_back_col is not None and grade_ahead_col is not None:

    grade_use = grade[
        ["ROUTE_ID", "MILEPOST", grade_back_col, grade_ahead_col]
    ].copy()

    grade_use = grade_use.dropna(subset=["ROUTE_ID", "MILEPOST"])

    grade_use = grade_use.rename(
        columns={
            "MILEPOST": "GRADE_MILEPOST",
            grade_back_col: "GRADE_BACK_SRC",
            grade_ahead_col: "GRADE_AHEAD_SRC",
        }
    )

    grade_groups = {
        route: g.sort_values("GRADE_MILEPOST").reset_index(drop=True)
        for route, g in grade_use.groupby("ROUTE_ID")
    }

    for idx, row in df.iterrows():
        route = row["ROUTE_ID"]
        mp = row["MILEPOST"]

        if pd.isna(route) or pd.isna(mp):
            continue

        g = grade_groups.get(route)

        if g is None or g.empty:
            continue

        diff = (g["GRADE_MILEPOST"] - mp).abs()
        nearest_idx = diff.idxmin()

        if diff.loc[nearest_idx] <= 0.05:
            df.at[idx, "GRADE_MILEPOST"] = g.loc[nearest_idx, "GRADE_MILEPOST"]
            df.at[idx, "GRADE_BACK"] = g.loc[nearest_idx, "GRADE_BACK_SRC"]
            df.at[idx, "GRADE_AHEAD"] = g.loc[nearest_idx, "GRADE_AHEAD_SRC"]


# ============================================================
# 10. Feature engineering
# ============================================================

df["IS_NIGHT"] = (
    df["LIGHT"]
    .astype(str)
    .str.contains("DARK|NIGHT", case=False, na=False)
    .astype(int)
)

df["ADVERSE_WEATHER"] = (
    ~df["WEATHER"]
    .astype(str)
    .str.contains("CLEAR|NORMAL|NONE", case=False, na=False)
).astype(int)

df["WORK_ZONE"] = (
    df["WKZONE"]
    .fillna(0)
    .astype(str)
    .str.contains("1|Y|YES|WORK", case=False, na=False)
    .astype(int)
)

df["HIGH_SPEED"] = (
    pd.to_numeric(df["MAX_SPDLIMIT"], errors="coerce") >= 55
).fillna(False).astype(int)

df["SHARP_CURVE"] = (
    pd.to_numeric(df["CURVE_CURVE_RADIUS"], errors="coerce") < 1000
).fillna(False).astype(int)

df["MULTIVEHICLE"] = (
    pd.to_numeric(df["NUMVEHS"], errors="coerce") > 1
).fillna(False).astype(int)

if "ROAD_TOTAL_AADT" in df.columns:
    aadt = pd.to_numeric(df["ROAD_TOTAL_AADT"], errors="coerce")
    df["HIGH_AADT"] = (aadt > aadt.median()).fillna(False).astype(int)
else:
    df["HIGH_AADT"] = 0

df["ANY_TRUCK"] = df["ANY_TRUCK"].fillna(0).astype(int)


# ============================================================
# 11. Crash scenario classification
# ============================================================

def classify_scenario(row):
    text = " ".join([
        str(row.get("ACCTYPE", "")),
        str(row.get("COLTYPE1", "")),
        str(row.get("COLTYPE2", "")),
        str(row.get("OBJECT1", "")),
        str(row.get("OBJECT2", "")),
        str(row.get("EVENT1_MODE", "")),
        str(row.get("EVENT2_MODE", "")),
        str(row.get("EVENT3_MODE", "")),
        str(row.get("EVENT4_MODE", "")),
        str(row.get("IMPACT", "")),
    ]).upper()

    if "REAR" in text:
        return "rear_end"

    if "ANGLE" in text or "INTERSECTION" in text or "TURN" in text:
        return "intersection_crossing"

    if "SIDE" in text or "SIDESWIPE" in text or "LANE" in text:
        return "sideswipe_lane_change"

    if "FIXED" in text or "OBJECT" in text or "OVERTURN" in text:
        return "lane_departure"

    if pd.to_numeric(row.get("NUMVEHS", np.nan), errors="coerce") == 1:
        return "lane_departure"

    return "other"


df["SCENARIO"] = df.apply(classify_scenario, axis=1)


# ============================================================
# 12. AV baseline assumptions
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


def context_modifier(row):
    modifier = 1.0

    if row["IS_NIGHT"] == 1:
        modifier *= 0.85

    if row["ADVERSE_WEATHER"] == 1:
        modifier *= 0.75

    if row["WORK_ZONE"] == 1:
        modifier *= 0.65

    if row["SHARP_CURVE"] == 1:
        modifier *= 0.75

    if row["ANY_TRUCK"] == 1:
        modifier *= 0.85

    if row["HIGH_SPEED"] == 1:
        modifier *= 0.90

    if row["HIGH_AADT"] == 1:
        modifier *= 0.90

    return modifier


def prevention_probability(row, baseline):
    base = BASE_PREVENTABILITY[baseline].get(row["SCENARIO"], 0.05)
    p = base * context_modifier(row)
    return float(np.clip(p, 0, 1))

# ============================================================
# Data validation before simulation
# ============================================================

print("\nValidation checks:")
print("Total rows in df:", len(df))
print("Non-missing CASENO:", df["CASENO"].notna().sum())
print("Unique CASENO:", df["CASENO"].nunique())
print("Duplicate CASENO rows:", df.duplicated(subset=["CASENO"]).sum())

# Keep only valid unique crash records
df = df[df["CASENO"].notna()].copy()
df = df.drop_duplicates(subset=["CASENO"]).copy()

print("\nAfter cleaning:")
print("Total rows in df:", len(df))
print("Unique CASENO:", df["CASENO"].nunique())


# Before simulation, keep one record per crash after sorting by match quality
df = df[df["CASENO"].notna()].copy()
df = df.drop_duplicates(subset=["CASENO"], keep="first").copy()


# ============================================================
# 13. Monte Carlo simulation
# ============================================================

def simulate(df, baseline, n_iter=1000, seed=42):
    rng = np.random.default_rng(seed)

    probs = df.apply(lambda r: prevention_probability(r, baseline), axis=1).to_numpy()

    fatalities = pd.to_numeric(df["TOT_KILL"], errors="coerce").fillna(0).to_numpy()
    injuries = pd.to_numeric(df["TOT_INJ"], errors="coerce").fillna(0).to_numpy()

    rows = []

    for _ in range(n_iter):
        prevented = rng.random(len(df)) < probs

        rows.append(
            {
                "baseline": baseline,
                "prevented_crashes": int(prevented.sum()),
                "prevented_fatalities": fatalities[prevented].sum(),
                "prevented_injuries": injuries[prevented].sum(),
            }
        )

    return pd.DataFrame(rows)


results = pd.concat(
    [simulate(df, baseline) for baseline in BASE_PREVENTABILITY.keys()],
    ignore_index=True,
)


# ============================================================
# 14. Summaries
# ============================================================

summary = (
    results.groupby("baseline")
    .agg(
        mean_prevented_crashes=("prevented_crashes", "mean"),
        lower_95_crashes=("prevented_crashes", lambda x: np.percentile(x, 2.5)),
        upper_95_crashes=("prevented_crashes", lambda x: np.percentile(x, 97.5)),
        mean_prevented_fatalities=("prevented_fatalities", "mean"),
        mean_prevented_injuries=("prevented_injuries", "mean"),
    )
    .reset_index()
)

total_crashes = len(df)
summary["percent_prevented"] = (
    summary["mean_prevented_crashes"] / total_crashes * 100
)
summary["percent_prevented"] = summary["percent_prevented"].round(2)
print(summary)


summary_display = summary.copy()
summary_display["percent_prevented"] = summary_display["percent_prevented"].map(lambda x: f"{x:.2f}%")

print(summary_display)


scenario_summary = (
    df.groupby("SCENARIO")
    .agg(
        crashes=("CASENO", "size"),
        fatalities=("TOT_KILL", "sum"),
        injuries=("TOT_INJ", "sum"),
    )
    .reset_index()
)


# ============================================================
# 15. Save outputs
# ============================================================

df.to_csv("processed_wa23_crash_scenarios.csv", index=False)
results.to_csv("wa23_monte_carlo_results.csv", index=False)
summary.to_csv("wa23_simulation_summary.csv", index=False)
scenario_summary.to_csv("wa23_scenario_summary.csv", index=False)
summary_display.to_csv("wa23_simulation_summary_percent.csv", index=False)

print("\nSimulation summary:")
print(summary)

print("\nScenario summary:")
print(scenario_summary)

print("\nDone. Files saved:")
print("processed_wa23_crash_scenarios.csv")
print("wa23_monte_carlo_results.csv")
print("wa23_simulation_summary.csv")
print("wa23_scenario_summary.csv")