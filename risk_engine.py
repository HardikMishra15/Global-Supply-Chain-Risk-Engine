"""
risk_engine.py
--------------
Global Supply Chain Risk Engine

Trains a Random Forest classifier to predict shipment delays from
logistics + environmental + geopolitical features, runs feature
importance analysis, and applies a Risk Alert threshold to flag
high-probability delays for operations teams.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_and_encode(path="shipment_data.csv"):
    df = pd.read_csv(path)

    categorical_cols = ["origin_region", "destination_region", "carrier", "shipment_mode"]
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col])
        encoders[col] = le

    feature_cols = [
        "origin_region_enc", "destination_region_enc", "carrier_enc",
        "shipment_mode_enc", "distance_km", "shipment_weight_kg",
        "customs_declarations", "geopolitical_risk_index",
        "weather_severity_index", "port_congestion_index",
        "carrier_reliability_score"
    ]
    return df, feature_cols


def train_model(df, feature_cols):
    X = df[feature_cols]
    y = df["delayed"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)

    print(f"\nModel Accuracy: {acc:.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["On-Time", "Delayed"]))

    return model, X_test, y_test, y_pred, y_proba, acc


def feature_importance_analysis(model, feature_cols):
    importances = pd.Series(model.feature_importances_, index=feature_cols)
    importances = importances.sort_values(ascending=False)

    print("\nFeature Importance Ranking:")
    for name, score in importances.items():
        print(f"  {name:30s} {score:.4f}")

    plt.figure(figsize=(9, 6))
    importances.sort_values().plot(kind="barh", color="#1F3864")
    plt.title("Feature Importance - Shipment Delay Prediction")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    print("Saved feature_importance.png")

    return importances


def risk_alert_logic(df, X_test, y_proba, threshold=0.6):
    """
    Flags shipments as HIGH RISK if predicted delay probability
    exceeds the threshold -- output an operations-ready alert table.
    """
    test_df = df.loc[X_test.index].copy()
    test_df["predicted_delay_probability"] = np.round(y_proba, 3)
    test_df["risk_alert"] = np.where(
        test_df["predicted_delay_probability"] >= threshold, "HIGH RISK", "NORMAL"
    )

    alerts = test_df[test_df["risk_alert"] == "HIGH RISK"].sort_values(
        "predicted_delay_probability", ascending=False
    )

    cols_to_show = [
        "shipment_id", "origin_region", "destination_region", "carrier",
        "geopolitical_risk_index", "weather_severity_index",
        "predicted_delay_probability", "risk_alert"
    ]
    alerts[cols_to_show].to_csv("high_risk_alerts.csv", index=False)
    print(f"\nFlagged {len(alerts)} shipments as HIGH RISK (threshold={threshold})")
    print("Saved high_risk_alerts.csv")
    return alerts


def main():
    df, feature_cols = load_and_encode()
    model, X_test, y_test, y_pred, y_proba, acc = train_model(df, feature_cols)
    importances = feature_importance_analysis(model, feature_cols)
    risk_alert_logic(df, X_test, y_proba, threshold=0.6)

    with open("model_summary.txt", "w") as f:
        f.write("GLOBAL SUPPLY CHAIN RISK ENGINE - MODEL SUMMARY\n")
        f.write("=" * 50 + "\n")
        f.write(f"Dataset size: {len(df)} shipment records\n")
        f.write("Model: Random Forest Classifier (300 trees)\n")
        f.write(f"Accuracy: {acc:.2%}\n\n")
        f.write("Top 5 Feature Importances:\n")
        for name, score in importances.head(5).items():
            f.write(f"  {name}: {score:.4f}\n")

    print("\nSaved model_summary.txt")


if __name__ == "__main__":
    main()
