"""F1 finishing-position predictor v2.

Adds per-driver features so the model can re-order the grid:
  grid, quali_pos, grid_drop (penalty demotion = grid - quali),
  driver form (avg finish & avg quali, last 5 races),
  team form (avg finish & avg quali of both cars, last 5 races),
  circuit_avg_overtakes (expanding, prior races only).
All features use only information available before the race starts.

Backtest: walk-forward over 2026 - for each race, train on 2014..previous race,
predict that race, compare to v1 (= grid order) and the actual result.

Usage: python v2_model.py <f1db_csv_dir> <out_dir>
"""
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor

D, OUT = sys.argv[1], sys.argv[2]
races = pd.read_csv(f"{D}/f1db-races.csv")
res = pd.read_csv(f"{D}/f1db-races-race-results.csv", low_memory=False).drop(columns=["year", "round"])
races = races[races.year >= 2010]
df = res.merge(races[["id", "year", "round", "circuitId", "grandPrixId"]], left_on="raceId", right_on="id")
df = df[~df.positionText.isin(["DNQ", "DNPQ", "DNP", "DNS"])].sort_values(["raceId", "positionDisplayOrder"])

field = df.groupby("raceId").driverId.transform("size")
df["field"] = field
df["finished"] = df.positionNumber.notna()
# grid: pit-lane / missing -> back of the field; quali missing -> grid
df["grid"] = df.gridPositionNumber.fillna(field)
df["quali"] = df.qualificationPositionNumber.fillna(df.grid)
df["grid_drop"] = (df.grid - df.quali).clip(lower=0)
# outcome used for form features: finish position, DNF counted as last
df["fin_for_form"] = df.positionNumber.fillna(field)


def rolling_prev(g, col, n=5):
    return g[col].transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())


df = df.sort_values(["raceId", "positionDisplayOrder"]).reset_index(drop=True)
gd = df.groupby("driverId", sort=False)
df["drv_fin5"] = rolling_prev(gd, "fin_for_form")
df["drv_q5"] = rolling_prev(gd, "quali")

# team form: per team per race average, then rolling over previous races
team_race = df.groupby(["constructorId", "raceId"], sort=False).agg(t_fin=("fin_for_form", "mean"), t_q=("quali", "mean")).reset_index()
team_race = team_race.sort_values("raceId")
gt = team_race.groupby("constructorId", sort=False)
team_race["team_fin5"] = rolling_prev(gt, "t_fin")
team_race["team_q5"] = rolling_prev(gt, "t_q")
df = df.merge(team_race[["constructorId", "raceId", "team_fin5", "team_q5"]], on=["constructorId", "raceId"], how="left")

# circuit_avg_overtakes: expanding mean over prior races at the circuit (full f1db history)
allr = pd.read_csv(f"{D}/f1db-races-race-results.csv", low_memory=False)[["raceId", "positionsGained"]]
allr = allr.merge(pd.read_csv(f"{D}/f1db-races.csv")[["id", "circuitId"]], left_on="raceId", right_on="id")
pr = allr.assign(g=allr.positionsGained.clip(lower=0)).groupby(["raceId", "circuitId"]).g.sum().reset_index().sort_values("raceId")
pr["avg_ot"] = pr.groupby("circuitId").g.transform(lambda s: s.shift(1).expanding().mean())
df = df.merge(pr[["raceId", "avg_ot"]], on="raceId", how="left")

FEATS = ["grid", "quali", "grid_drop", "drv_fin5", "drv_q5", "team_fin5", "team_q5", "avg_ot"]
data = df[df.year >= 2014].copy()
data["target"] = data.positionNumber

test_ids = sorted(data[data.year == 2026].raceId.unique())
rows = []
coefs = None
for rid in test_ids:
    tr = data[(data.raceId < rid) & data.finished]
    te = data[data.raceId == rid].copy()
    med = tr[FEATS].median()
    lin = LinearRegression().fit(tr[FEATS].fillna(med), tr.target)
    gbm = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=4, min_samples_leaf=40,
                                        l2_regularization=1.0, random_state=0).fit(tr[FEATS], tr.target)
    te["p_lin"] = lin.predict(te[FEATS].fillna(med))
    te["p_gbm"] = gbm.predict(te[FEATS])
    te["p_ens"] = (te.p_lin + te.p_gbm) / 2
    rows.append(te)
    coefs = dict(zip(FEATS, lin.coef_.round(3)))
bt = pd.concat(rows)

# evaluate on classified finishers: rank predictions within the finishers, compare to actual position
fin = bt[bt.finished].copy()
for c in ["grid", "p_lin", "p_gbm", "p_ens"]:
    fin["r_" + c] = fin.groupby("raceId")[c].rank(method="first")
fin["actual"] = fin.groupby("raceId").positionNumber.rank(method="first")

def race_metrics(g):
    out = {"race": g.grandPrixId.iloc[0], "round": int(g["round"].iloc[0])}
    for c, name in [("r_grid", "v1"), ("r_p_lin", "v2_lin"), ("r_p_gbm", "v2_gbm"), ("r_p_ens", "v2_ens")]:
        out[name + "_mae"] = np.mean(np.abs(g[c] - g.actual))
    return pd.Series(out)

per_race = fin.groupby("raceId").apply(race_metrics, include_groups=False).reset_index(drop=True)

def top10(df_all, col):
    hits = []
    for rid, g in df_all.groupby("raceId"):
        p = set(g.nsmallest(10, col).driverId)
        a = set(g[g.positionNumber <= 10].driverId)
        hits.append(len(p & a))
    return np.mean(hits)

def winner(df_all, col):
    return np.mean([g.nsmallest(1, col).driverId.iloc[0] == g[g.positionNumber == 1].driverId.iloc[0]
                    for _, g in df_all.groupby("raceId")])

def spearman(col):
    return fin.groupby("raceId").apply(lambda g: g[col].corr(g.actual, method="spearman"), include_groups=False).mean()

summary = pd.DataFrame({
    "model": ["v1 (grid order)", "v2 linear", "v2 gradient boosting", "v2 ensemble"],
    "MAE (places)": [fin.eval("abs(r_grid-actual)").mean(), fin.eval("abs(r_p_lin-actual)").mean(),
                     fin.eval("abs(r_p_gbm-actual)").mean(), fin.eval("abs(r_p_ens-actual)").mean()],
    "Spearman": [spearman("r_grid"), spearman("r_p_lin"), spearman("r_p_gbm"), spearman("r_p_ens")],
    "Top-10 hits /10": [top10(bt, "grid"), top10(bt, "p_lin"), top10(bt, "p_gbm"), top10(bt, "p_ens")],
    "Winner correct": [winner(bt, "grid"), winner(bt, "p_lin"), winner(bt, "p_gbm"), winner(bt, "p_ens")],
}).round(2)

print("Linear coefficients (trained up to the last race):", coefs)
print(f"\n2026 walk-forward backtest, {len(test_ids)} races, {len(fin)} finisher rows\n")
print(summary.to_string(index=False))
print("\nPer race MAE:\n", per_race.round(2).to_string(index=False))

# driver-by-driver detail for the most recent race
last = bt[bt.raceId == test_ids[-1]].copy()
drv = pd.read_csv(f"{D}/f1db-drivers.csv")[["id", "lastName"]]
last = last.merge(drv, left_on="driverId", right_on="id", how="left")
last["v2_pred_order"] = last.p_ens.rank(method="first").astype(int)
last = last.sort_values("v2_pred_order")
print(f"\n{last.grandPrixId.iloc[0]} detail (v2 ensemble):")
print(last[["lastName", "grid", "quali", "v2_pred_order", "positionText"]].to_string(index=False))

summary.to_csv(f"{OUT}/v2_backtest_summary.csv", index=False)
per_race.to_csv(f"{OUT}/v2_backtest_per_race.csv", index=False)
last[["lastName", "grid", "quali", "v2_pred_order", "positionText", "p_lin", "p_gbm", "p_ens"]].to_csv(f"{OUT}/v2_last_race_detail.csv", index=False)
