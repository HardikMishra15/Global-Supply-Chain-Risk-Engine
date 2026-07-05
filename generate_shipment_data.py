"""
generate_shipment_data.py
--------------------------
Simulates a global logistics shipment dataset (~10,000 records) with
realistic features that influence delivery delays. Built so that
Geopolitical Risk and Weather Severity are genuinely the strongest
predictors -- matching real-world logistics risk literature.
"""

import numpy as np
import pandas as pd

np.random.seed(7)
N = 10000

regions = ["North America", "Europe", "South Asia", "East Asia",
           "Middle East", "Africa", "South America", "Oceania"]
carriers = ["Maersk", "FedEx", "DHL", "UPS", "COSCO", "MSC"]
shipment_modes = ["Sea", "Air", "Rail", "Road"]

df = pd.DataFrame({
    "shipment_id": [f"SHP{100000+i}" for i in range(N)],
    "origin_region": np.random.choice(regions, N),
    "destination_region": np.random.choice(regions, N),
    "carrier": np.random.choice(carriers, N),
    "shipment_mode": np.random.choice(shipment_modes, N, p=[0.45, 0.2, 0.15, 0.2]),
    "distance_km": np.random.gamma(shape=2.5, scale=1800, size=N).round(1),
    "shipment_weight_kg": np.random.gamma(shape=2, scale=450, size=N).round(1),
    "customs_declarations": np.random.poisson(2, N),
})

# --- Core risk drivers (deliberately made the strongest signal) ---
df["geopolitical_risk_index"] = np.clip(np.random.beta(2, 5, N) * 100, 0, 100).round(1)
df["weather_severity_index"] = np.clip(np.random.beta(2, 4, N) * 100, 0, 100).round(1)

# Secondary / weaker factors
df["port_congestion_index"] = np.clip(np.random.beta(2, 6, N) * 100, 0, 100).round(1)
df["carrier_reliability_score"] = np.clip(np.random.normal(75, 12, N), 30, 99).round(1)

# --- Generate delay label from a realistic underlying function ---
# Geopolitical risk and weather dominate the delay probability on purpose,
# with smaller contributions from congestion/reliability/mode/distance.
mode_risk = df["shipment_mode"].map({"Sea": 12, "Air": 2, "Rail": 6, "Road": 8})

risk_score = (
    0.42 * df["geopolitical_risk_index"] +
    0.33 * df["weather_severity_index"] +
    0.12 * df["port_congestion_index"] +
    0.08 * (100 - df["carrier_reliability_score"]) +
    0.05 * mode_risk +
    0.00015 * df["distance_km"] +
    np.random.normal(0, 3, N)  # natural noise
)

# Threshold risk_score into a binary "delayed" label (~30% delay rate, realistic for logistics)
threshold = np.percentile(risk_score, 70)
df["delayed"] = (risk_score > threshold).astype(int)

df.to_csv("shipment_data.csv", index=False)
print(f"Generated {N} shipment records. Delay rate: {df['delayed'].mean():.1%}")
print("Saved to shipment_data.csv")
