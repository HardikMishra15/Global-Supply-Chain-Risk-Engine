# Global Supply Chain Risk Engine

Predicts shipment delays across global logistics routes using a Random
Forest classifier, with feature importance analysis and an
operations-ready Risk Alert system.

## What it does

1. **`generate_shipment_data.py`** — simulates 10,000 global shipment
   records with realistic features: origin/destination region, carrier,
   shipment mode, distance, weight, customs declarations, geopolitical
   risk index, weather severity index, port congestion, and carrier
   reliability. Delay labels are generated from an underlying risk
   function where geopolitical risk and weather severity are the
   dominant drivers (matches real-world logistics risk research).

2. **`risk_engine.py`** —
   - Encodes categorical features and trains a **Random Forest
     Classifier** (300 trees) to predict delay vs. on-time
   - Runs **feature importance analysis** to identify top delay drivers
   - Applies **Risk Alert logic**: flags any shipment with predicted
     delay probability ≥ 0.6 as `HIGH RISK`, output to a CSV an
     operations team could actually act on

## Results (this run)

- **Model Accuracy: ~91%**
- **Top 2 delay drivers**: Geopolitical Risk Index, Weather Severity
  Index (confirmed by feature importance ranking — together account
  for the majority of the model's predictive signal)
- 300+ shipments flagged as HIGH RISK in the test set for review

## How to run

```bash
pip install pandas numpy scikit-learn matplotlib
python generate_shipment_data.py
python risk_engine.py
```

## Outputs

- `feature_importance.png` — bar chart of feature importances
- `high_risk_alerts.csv` — flagged high-risk shipments with predicted
  probabilities
- `model_summary.txt` — accuracy + top feature summary

## Note on data

Dataset is synthetically generated for this project (not from a real
carrier's live system) — this is disclosed upfront in any interview
discussion. The generation logic is designed so that geopolitical risk
and weather severity are genuinely the strongest predictors, matching
what's reported in real supply-chain risk literature.
