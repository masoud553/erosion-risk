RiverSense - Riverbank Erosion Risk Prediction (SE-331)
Created: 2026-11-28 08:45

IMPORTANT - READ FIRST
The dataset has no real erosion labels. The model was trained on a PROXY label:
"a high-risk condition (high/rapidly falling water, wet soil, heavy rain, or a bank
movement) occurs within the next 60 minutes". The scores below measure how well the
model forecasts that proxy. They are NOT real-world erosion accuracy.
Real accuracy needs field data with real erosion events (see the proposal, Risks and Assumptions).

HOW TO READ THE RESULTS
Compared with the no-ML baseline ('current risk continues'): F1 0.859 vs 0.745, ROC-AUC 0.954 vs 0.945. The model catches more events (higher recall) but the ROC-AUC gain is small, because the proxy label changes slowly and water level dominates it. Real erosion data is needed to show a real advantage.

BEST MODEL: SVM (chosen on validation ROC-AUC)
Test results: Accuracy 0.902, Precision 0.802, Recall 0.925, F1 0.859, ROC-AUC 0.954

ALL MODELS (test set)
                           Model  Val ROC-AUC  Threshold  Accuracy  Precision  Recall    F1  ROC-AUC
             Logistic Regression        0.943      0.407     0.866      0.717   0.969 0.824    0.947
                   Random Forest        0.848      0.370     0.844      0.741   0.796 0.767    0.903
                         XGBoost        0.930      0.201     0.859      0.754   0.837 0.793    0.919
                             SVM        0.948      0.205     0.902      0.802   0.925 0.859    0.954
Baseline: current risk continues        0.913      0.533     0.858      0.891   0.639 0.745    0.945

RISK LEVELS (probability): {'medium': 0.1026, 'high': 0.2053, 'critical': 0.9674}
Warning (LED + buzzer) only after 3 High/Critical predictions in a row.

FILES
erosion_risk_model.joblib          trained model + settings (load with predict_risk.py)
riverbank_features.py              cleaning + feature code (same code as training)
predict_risk.py                    predict(raw_dataframe, bundle) -> probability, level, warning
model_comparison.csv               results of all models
feature_importance.csv             most important inputs
test_predictions.csv               predictions on the test period
processed_dataset_PROXY_labels.csv features + proxy labels + train/val/test split
thresholds.json                    risk-level thresholds
plots/                             charts for the report

HOW TO USE THE MODEL
  pip install scikit-learn pandas numpy joblib xgboost
  python predict_risk.py RiverSense_5000_Sensor_Dataset.csv
Use the same scikit-learn version as training: 1.6.1
The input needs about 6 hours of recent readings per station.
Always show: "Risk estimate only, not a guarantee. Always follow official disaster-management guidance."
