"""Predict the top 10 for an upcoming race with Model 1 (spec linear regression).

The dataset must hold placeholder rows for the upcoming race (positionText = "TBD").

Grid CSV columns: driverId, grid (after penalties), quali (qualifying position)
  optional: quali_gap_pct  (if missing, filled from typical gap for that grid slot)
Weather: pass wet=1 if rain is forecast, else 0.

Usage: python top10_predict.py <f1_top10_dataset.csv> <grid.csv> <wet 0|1>
"""
import sys
import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv(sys.argv[1])
grid = pd.read_csv(sys.argv[2])
wet = int(sys.argv[3])
SPEC = ["grid", "quali_gap_pct", "drv_avg_fin5", "team_avg_fin5", "drv_gain5", "drv_dnf_rate",
        "drv_circuit_avg", "circuit_overtakes", "wet", "grid_penalty"]

hist = df[(df.positionText != "TBD") & df.finished.astype(bool)]
model = LinearRegression().fit(hist[SPEC], hist.finish_pos)

up = df[df.positionText == "TBD"].drop(columns=["grid", "grid_penalty", "wet"])
if "quali_gap_pct" in grid:
    up = up.drop(columns=["quali_gap_pct"])
up = up.merge(grid, on="driverId", how="inner")
if up.empty:
    sys.exit("No upcoming-race rows matched: the dataset needs positionText = TBD rows for these driverIds.")
up["grid_penalty"] = (up.grid - up.quali).clip(lower=0)
up["wet"] = wet
if "quali_gap_pct" not in grid:
    typical = hist.groupby(hist.grid.clip(upper=22)).quali_gap_pct.median()
    up["quali_gap_pct"] = up.grid.clip(upper=22).map(typical)

up["predicted_finish"] = model.predict(up[SPEC])
up = up.sort_values("predicted_finish").reset_index(drop=True)
up.index += 1
print(f"{up.grandPrixId.iloc[0]} {int(up.year.iloc[0])} - predicted top 10 (Model 1, backtest top-10 accuracy 77.5%)")
print(up.head(10)[["driverId", "constructorId", "grid", "predicted_finish"]].round(1).to_string())
print("\nRest of the field:")
print(up.iloc[10:][["driverId", "grid", "predicted_finish"]].round(1).to_string())
