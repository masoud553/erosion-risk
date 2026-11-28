
# predict_risk.py
# Use the saved model for new sensor readings (this is what the FastAPI backend calls).
#
# Example:
#   python predict_risk.py RiverSense_5000_Sensor_Dataset.csv
#
# The input needs the same columns as the original CSV and about 6 hours of history
# per station (the features look back up to 6 hours).

import sys
import joblib
import numpy as np
import pandas as pd
from riverbank_features import clean_readings, build_features

DISCLAIMER = ("Risk estimate only, not a guarantee. Always follow official "
              "disaster-management guidance.")


def load_bundle(path="erosion_risk_model.joblib"):
    return joblib.load(path)


def level_from_probability(p, thr):
    return np.where(p >= thr["critical"], "Critical",
           np.where(p >= thr["high"], "High",
           np.where(p >= thr["medium"], "Medium", "Low")))


def predict(raw_df, bundle):
    df, _ = clean_readings(raw_df)
    df = build_features(df, baseline=bundle["baseline"])
    proba = bundle["model"].predict_proba(df[bundle["features"]])[:, 1]

    df["erosion_probability_pct"] = (proba * 100).round(1)
    df["risk_level"] = level_from_probability(proba, bundle["thresholds"])

    # AI-05: warn only when High/Critical persists for k predictions in a row
    k = bundle["consecutive_k"]
    is_high = df["risk_level"].isin(["High", "Critical"]).astype(int)
    df["warning"] = 0
    for _, g in df.sort_values("timestamp").groupby("station_id"):
        ok = is_high.loc[g.index].rolling(k).min().fillna(0) == 1
        df.loc[g.index, "warning"] = ok.astype(int)

    df["note"] = DISCLAIMER
    df["probability_raw"] = proba
    return df[["timestamp", "station_id", "erosion_probability_pct", "risk_level",
               "warning", "probability_raw", "note"]]


if __name__ == "__main__":
    bundle = load_bundle()
    raw = pd.read_csv(sys.argv[1], encoding="utf-8-sig")
    result = predict(raw, bundle)
    print(result.tail(10).drop(columns=["probability_raw"]).to_string(index=False))
