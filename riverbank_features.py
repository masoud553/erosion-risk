
# riverbank_features.py
# Cleaning + feature engineering for the RiverSense riverbank erosion project.
# The same code is used for TRAINING (in the notebook) and for PREDICTION (backend),
# so the model always sees features built the same way.

import numpy as np
import pandas as pd

# ---- 1. Column names -------------------------------------------------------
# The CSV has long names; we shorten the ones we use.
RAW_RENAME = {
    "water_level_cm_simulated": "water_level_cm",
    "mpu6050_rotation_x_deg": "rot_x",
    "mpu6050_rotation_y_deg": "rot_y",
    "mpu6050_acceleration_x_g": "acc_x",
    "mpu6050_acceleration_y_g": "acc_y",
    "mpu6050_acceleration_z_g": "acc_z",
    "rain_sensor_raw": "rain_raw",
    "soil_moisture_20cm_raw": "soil_20",
    "soil_moisture_40cm_raw": "soil_40",
    "soil_moisture_60cm_raw": "soil_60",
}

# Anything outside these ranges is treated as a bad reading (FR-04).
VALID_RANGES = {
    "water_level_cm": (0, 600),
    "rot_x": (-180, 180),
    "rot_y": (-180, 180),
    "acc_x": (-4, 4),
    "acc_y": (-4, 4),
    "acc_z": (-4, 4),
    "rain_raw": (0, 100),
    "rain_detected": (0, 1),
    "soil_20": (0, 100),
    "soil_40": (0, 100),
    "soil_60": (0, 100),
    "temperature_c": (-10, 60),
    "humidity_percent": (0, 100),
}

# A reading is a "bank movement" if tilt or shaking is far from the station's normal.
TILT_ALARM_DEG = 15
ACCEL_ALARM_G = 0.15

# These are the inputs of the ML model, in a fixed order.
FEATURES = [
    "station_code",
    "water_level_smooth", "level_change_1h", "level_change_3h",
    "rain_acc_1h", "rain_acc_3h", "rain_acc_6h", "rain_events_6h",
    "soil_20_smooth", "soil_40_smooth", "soil_60_smooth", "soil_mean",
    "temperature_c", "humidity_percent",
    "tilt_dev", "tilt_dev_max_1h", "vibration_1h", "bank_anomaly_6h",
]


# ---- 2. Cleaning (FR-04) ---------------------------------------------------
def clean_readings(df):
    # Returns (clean_dataframe, report). Never crashes on missing/invalid values.
    df = df.copy()
    df.columns = [str(c).strip().lstrip("﻿") for c in df.columns]
    df = df.rename(columns=RAW_RENAME)

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", "station_id"])
    df = df.drop_duplicates(subset=["timestamp", "station_id"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    report = {}
    for col, (low, high) in VALID_RANGES.items():
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
        bad = df[col].isna() | (df[col] < low) | (df[col] > high)
        report[col] = int(bad.sum())
        df.loc[bad, col] = np.nan

    cols = list(VALID_RANGES)
    # Fill short gaps with the last good value of the same station,
    # then anything left with that station's median.
    df[cols] = df.groupby("station_id")[cols].transform(lambda s: s.ffill(limit=3))
    for col in cols:
        df[col] = df[col].fillna(df.groupby("station_id")[col].transform("median"))
        df[col] = df[col].fillna(df[col].median())
    return df, report


# ---- 3. Normal position of each station (calibration baseline) -------------
def compute_baseline(df):
    # The median tilt/acceleration of each station = its "normal" position.
    cols = ["rot_x", "rot_y", "acc_x", "acc_y", "acc_z"]
    return df.groupby("station_id")[cols].median().to_dict(orient="index")


def add_bank_movement(df, baseline):
    base = pd.DataFrame.from_dict(baseline, orient="index")
    fallback = base.median()
    b = base.reindex(df["station_id"].values).fillna(fallback)
    b.index = df.index
    df["tilt_dev"] = np.maximum((df["rot_x"] - b["rot_x"]).abs(),
                                (df["rot_y"] - b["rot_y"]).abs())
    df["accel_dev"] = np.sqrt((df["acc_x"] - b["acc_x"]) ** 2
                              + (df["acc_y"] - b["acc_y"]) ** 2
                              + (df["acc_z"] - b["acc_z"]) ** 2)
    df["bank_anomaly"] = ((df["tilt_dev"] > TILT_ALARM_DEG)
                          | (df["accel_dev"] > ACCEL_ALARM_G)).astype(int)
    return df


# ---- 4. Feature engineering (FR-05) ----------------------------------------
def _value_minutes_ago(times, values, minutes):
    # For every row, the value that was recorded `minutes` earlier (nearest older reading).
    target = times - np.timedelta64(int(minutes), "m")
    idx = np.searchsorted(times, target, side="right") - 1
    idx = np.clip(idx, 0, None)
    return values[idx]


def _station_features(g):
    # All features for ONE station. They only look at the PAST (no future data).
    g = g.sort_values("timestamp")
    times = g["timestamp"].values
    s = g.set_index("timestamp")
    out = pd.DataFrame(index=g.index)

    # water level: smooth the noisy sensor, then how fast it is changing
    out["water_level_smooth"] = s["water_level_cm"].rolling("30min").mean().values
    level = out["water_level_smooth"].values
    out["level_change_1h"] = level - _value_minutes_ago(times, level, 60)
    out["level_change_3h"] = level - _value_minutes_ago(times, level, 180)

    # accumulated rainfall over the last 1, 3 and 6 hours
    out["rain_acc_1h"] = s["rain_raw"].rolling("60min").sum().values
    out["rain_acc_3h"] = s["rain_raw"].rolling("180min").sum().values
    out["rain_acc_6h"] = s["rain_raw"].rolling("360min").sum().values
    out["rain_events_6h"] = s["rain_detected"].rolling("360min").sum().values

    # soil moisture (smoothed over 1 hour)
    for depth in ["20", "40", "60"]:
        out["soil_" + depth + "_smooth"] = s["soil_" + depth].rolling("60min").mean().values
    out["soil_mean"] = out[["soil_20_smooth", "soil_40_smooth", "soil_60_smooth"]].mean(axis=1)

    # bank movement: biggest tilt in the last hour, shaking, recent anomaly
    out["tilt_dev_max_1h"] = s["tilt_dev"].rolling("60min").max().values
    out["vibration_1h"] = s["accel_dev"].rolling("60min").std().fillna(0).values
    out["bank_anomaly_6h"] = s["bank_anomaly"].rolling("360min").max().values
    return out


def build_features(df, baseline=None):
    # df must come from clean_readings(). Returns df + all FEATURES columns.
    df = df.copy()
    if baseline is None:
        baseline = compute_baseline(df)
    df = add_bank_movement(df, baseline)
    df["station_code"] = (pd.to_numeric(df["station_id"].astype(str).str.extract(r"(\d+)")[0],
                                        errors="coerce").fillna(0))
    blocks = [_station_features(g) for _, g in df.groupby("station_id")]
    feats = pd.concat(blocks).reindex(df.index)
    df = df.join(feats)
    df[FEATURES] = df[FEATURES].fillna(0)
    return df
