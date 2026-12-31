"""v4 feature builder: v2 features + extra driver variables. Everything uses only info
available before the race starts (prior races, or this weekend's quali/practice/sprint).

Usage: python v4_features.py <f1db_csv_dir> <out_pickle>
"""
import sys
import numpy as np
import pandas as pd

D, OUT = sys.argv[1], sys.argv[2]
rd = lambda n: pd.read_csv(f"{D}/f1db-{n}.csv", low_memory=False)
races = rd("races")
res = rd("races-race-results").drop(columns=["year", "round"])
races = races[races.year >= 2010]
df = res.merge(races[["id", "year", "round", "date", "circuitId", "grandPrixId"]], left_on="raceId", right_on="id")
df = df[~df.positionText.isin(["DNQ", "DNPQ", "DNP", "DNS"])].sort_values(["raceId", "positionDisplayOrder"]).reset_index(drop=True)

field = df.groupby("raceId").driverId.transform("size")
df["field"] = field
df["finished"] = df.positionNumber.notna()
df["grid"] = df.gridPositionNumber.fillna(field)
df["quali"] = df.qualificationPositionNumber.fillna(df.grid)
df["grid_drop"] = (df.grid - df.quali).clip(lower=0)
df["fin_for_form"] = df.positionNumber.fillna(field)
df["podium"] = (df.positionNumber <= 3).astype(float)
df["win"] = (df.positionNumber == 1).astype(float)
df["dnf"] = (~df.finished).astype(float)
df["gain"] = np.where(df.finished, df.grid - df.positionNumber, np.nan)

gd = df.groupby("driverId", sort=False)
prev_roll = lambda col, n: gd[col].transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())
prev_ewm = lambda col, span: gd[col].transform(lambda s: s.shift(1).ewm(span=span, min_periods=1).mean())

# --- v2 features ---
df["drv_fin5"] = prev_roll("fin_for_form", 5)
df["drv_q5"] = prev_roll("quali", 5)
tr = df.groupby(["constructorId", "raceId"], sort=False).agg(t_fin=("fin_for_form", "mean"), t_q=("quali", "mean")).reset_index().sort_values("raceId")
gt = tr.groupby("constructorId", sort=False)
tr["team_fin5"] = gt.t_fin.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
tr["team_q5"] = gt.t_q.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
df = df.merge(tr[["constructorId", "raceId", "team_fin5", "team_q5"]], on=["constructorId", "raceId"], how="left")
allr = rd("races-race-results")[["raceId", "positionsGained"]].merge(rd("races")[["id", "circuitId"]], left_on="raceId", right_on="id")
pr = allr.assign(g=allr.positionsGained.clip(lower=0)).groupby(["raceId", "circuitId"]).g.sum().reset_index().sort_values("raceId")
pr["avg_ot"] = pr.groupby("circuitId").g.transform(lambda s: s.shift(1).expanding().mean())
df = df.merge(pr[["raceId", "avg_ot"]], on="raceId", how="left")
df = df.sort_values(["raceId", "positionDisplayOrder"]).reset_index(drop=True)
gd = df.groupby("driverId", sort=False)

# --- NEW: this weekend's pace ---
q = rd("races-qualifying-results")
q = q[q.raceId.isin(df.raceId.unique())].copy()
# gap to the fastest time in the deepest segment the driver set a time in (robust to changing/wet conditions)
q["quali_gap_pct"] = np.nan
for col in ["timeMillis", "q1Millis", "q2Millis", "q3Millis"]:
    seg_gap = (q[col] / q.groupby("raceId")[col].transform("min") - 1) * 100
    q["quali_gap_pct"] = seg_gap.where(q[col].notna(), q.quali_gap_pct)
q["quali_gap_pct"] = q.quali_gap_pct.clip(upper=7)  # cap wet/outlier laps
df = df.merge(q[["raceId", "driverId", "quali_gap_pct"]].drop_duplicates(["raceId", "driverId"]), on=["raceId", "driverId"], how="left")

fps = []
for n in [1, 2, 3]:
    f = rd(f"races-free-practice-{n}-results")
    f = f[f.raceId.isin(df.raceId.unique()) & f.timeMillis.notna()].copy()
    f["g"] = (f.timeMillis / f.groupby("raceId").timeMillis.transform("min") - 1) * 100
    fps.append(f[["raceId", "driverId", "g"]])
fp = pd.concat(fps).groupby(["raceId", "driverId"]).g.mean().clip(upper=7).rename("fp_gap_pct").reset_index()
df = df.merge(fp, on=["raceId", "driverId"], how="left")

sp = rd("races-sprint-race-results")
sp = sp.assign(sprint_pos=sp.positionNumber.fillna(sp.groupby("raceId").driverId.transform("size")))
df = df.merge(sp[["raceId", "driverId", "sprint_pos"]], on=["raceId", "driverId"], how="left")

# --- NEW: driver history ---
df["drv_fin_ewm"] = prev_ewm("fin_for_form", 4)          # recency-weighted form
df["drv_q_ewm"] = prev_ewm("quali", 4)
df["drv_podium10"] = prev_roll("podium", 10)
df["drv_win10"] = prev_roll("win", 10)
df["drv_dnf10"] = prev_roll("dnf", 10)
df["drv_gain10"] = gd.gain.transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())  # racecraft
df["experience"] = gd.cumcount()  # starts since 2010
dob = rd("drivers").set_index("id").dateOfBirth
df["age"] = (pd.to_datetime(df.date) - pd.to_datetime(df.driverId.map(dob))).dt.days / 365.25
gdc = df.groupby(["driverId", "circuitId"], sort=False)
df["drv_circuit_avg"] = gdc.fin_for_form.transform(lambda s: s.shift(1).expanding().mean())
df["drv_circuit_n"] = gdc.cumcount()

# championship position before this race (standings after previous round, same season)
st = rd("races-driver-standings")[["raceId", "year", "round", "driverId", "positionNumber"]].rename(columns={"positionNumber": "champ_pos"})
st["round"] = st["round"] + 1
df = df.merge(st[["year", "round", "driverId", "champ_pos"]], on=["year", "round", "driverId"], how="left")

# teammate quali gap (from v3)
ts = df.groupby(["raceId", "constructorId"]).agg(sq=("quali", "sum"), n=("quali", "size")).reset_index()
df = df.merge(ts, on=["raceId", "constructorId"], how="left")
df["gap_q"] = np.where(df.n > 1, df.quali - (df.sq - df.quali) / (df.n - 1), np.nan)
df = df.sort_values(["raceId", "positionDisplayOrder"]).reset_index(drop=True)
df["tm_gap_q5"] = df.groupby("driverId", sort=False).gap_q.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())

df.drop(columns=["sq", "n", "gap_q", "id"], errors="ignore").to_pickle(OUT)
print(df.shape)
print(df[df.raceId == df.raceId.max()][["driverId", "grid", "quali_gap_pct", "fp_gap_pct", "sprint_pos", "drv_podium10",
                                        "drv_gain10", "drv_circuit_avg", "champ_pos", "positionText"]].round(2).to_string(index=False))
