"""F1 finishing-position predictor v1 (rebuild).

Linear regression on grid position, a wet/dry flag and the circuit's average places gained.
Trained on 2014-2021, tested on 2022 (the weather source stops at 2022).

Wet flag and circuit are the same for every driver in a race, so v1 always predicts the grid
order. That limitation is what v2 fixes.

Note: this is the November 2026 rebuild of the original v1 project, not its original code.

Usage: python v1_model.py <f1db_csv_dir> <weather_csv>
"""
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

D = sys.argv[1]
races = pd.read_csv(f"{D}/f1db-races.csv")
gp = pd.read_csv(f"{D}/f1db-grands-prix.csv")
res = pd.read_csv(f"{D}/f1db-races-race-results.csv", low_memory=False)
wx = pd.read_csv(sys.argv[2])

# circuit average: sum of positive grid->finish gains per race, averaged per circuit
pre = res.merge(races[["id", "circuitId"]], left_on="raceId", right_on="id")
per_race = pre.assign(g=pre.positionsGained.clip(lower=0)).groupby(["raceId", "circuitId"]).g.sum().reset_index()
circ = per_race.groupby("circuitId").g.mean()

# wet flag: join weather on year + GP name
races = races.merge(gp[["id", "name", "fullName"]].rename(columns={"id": "gpid"}), left_on="grandPrixId", right_on="gpid")
wx["wet"] = (wx.is_it_wet.str.strip() == "Wet").astype(int)
races["key"] = races.year.astype(str) + "|" + races.fullName.str.lower()
wx["key"] = wx.year.astype(str) + "|" + wx.name.str.lower()
races = races.merge(wx[["key", "wet"]], on="key", how="left")

df = res.drop(columns=["year"]).merge(races[["id", "year", "circuitId", "wet"]], left_on="raceId", right_on="id")
df = df[df.positionNumber.notna() & df.gridPositionNumber.notna()]
df["avg_ot"] = df.circuitId.map(circ)
X = ["gridPositionNumber", "wet", "avg_ot"]

data = df[(df.year >= 2014) & (df.year <= 2022)].dropna(subset=X)
train, test = data[data.year <= 2021], data[data.year == 2022]
m = LinearRegression().fit(train[X], train.positionNumber)
print("rows", len(data), "races", data.raceId.nunique())
print("coef", dict(zip(X, m.coef_.round(3))), "intercept", round(m.intercept_, 3))
print("2022 test: R2", round(m.score(test[X], test.positionNumber), 2),
      "MAE", round(np.mean(np.abs(m.predict(test[X]) - test.positionNumber)), 2))
print("2022 baseline (finish = grid): MAE", round(np.mean(np.abs(test.gridPositionNumber - test.positionNumber)), 2))
