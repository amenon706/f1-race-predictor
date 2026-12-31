"""Build the top-10 model dataset to spec: one row per driver per Grand Prix, 2014 onward.

The 10 predictors (all known before lights out - no leakage):
  grid               starting grid position after penalties (pit lane = back of field)
  quali_gap_pct      qualifying gap to the fastest time, % (within the last Q segment the driver reached)
  drv_avg_fin5       driver's average finish, previous 5 races (DNF counted as last)
  team_avg_fin5      team's average finish (both cars), previous 5 races
  drv_gain5          driver's average positions gained (grid - finish), previous 5 finishes
  drv_dnf_rate       driver's DNF rate, previous 20 races
  drv_circuit_avg    driver's average finish at this circuit in previous visits (none -> drv_avg_fin5)
  circuit_overtakes  circuit's historical avg places gained per race (higher = easier to pass)
  wet                1 if rain-affected race (stand-in for the forecast; Wikipedia labels to 2022,
                     race reports for 2023-2026)
  grid_penalty       places lost to grid penalties = grid - qualifying position (>= 0)
Targets: finish_pos (classified finishers), top10 (1/0, DNF = 0)

Usage: python top10_dataset.py <f1db_csv_dir> <weather_csv> <out_csv>
"""
import sys
import numpy as np
import pandas as pd

D, WX, OUT = sys.argv[1:4]
rd = lambda n: pd.read_csv(f"{D}/f1db-{n}.csv", low_memory=False)

races = rd("races")
gp = rd("grands-prix")
res = rd("races-race-results").drop(columns=["year", "round"])
races = races[races.year >= 2010]
df = res.merge(races[["id", "year", "round", "date", "circuitId", "grandPrixId"]], left_on="raceId", right_on="id")
df = df[~df.positionText.isin(["DNQ", "DNPQ", "DNP", "DNS"])]
df = df.sort_values(["raceId", "positionDisplayOrder"]).reset_index(drop=True)

field = df.groupby("raceId").driverId.transform("size")
df["field_size"] = field
df["finished"] = df.positionNumber.notna() & (df.positionText != "TBD")
df["finish_pos"] = df.positionNumber
df["top10"] = (df.positionNumber <= 10).astype(int)
df["grid"] = df.gridPositionNumber.fillna(field)
quali = df.qualificationPositionNumber.fillna(df.grid)
df["grid_penalty"] = (df.grid - quali).clip(lower=0)

# ---- driver / team form (previous races only: shift(1)) ----
df["_fin"] = df.positionNumber.fillna(field)                 # DNF counted as last
df["_dnf"] = (~df.finished & (df.positionText != "TBD")).astype(float)
df["_gain"] = np.where(df.finished, df.grid - df.positionNumber, np.nan)
gd = df.groupby("driverId", sort=False)
prev = lambda col, n: gd[col].transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())
df["drv_avg_fin5"] = prev("_fin", 5)
df["drv_gain5"] = gd["_gain"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
df["drv_dnf_rate"] = prev("_dnf", 20)

tm = df.groupby(["constructorId", "raceId"], sort=False)._fin.mean().rename("t").reset_index().sort_values("raceId")
tm["team_avg_fin5"] = tm.groupby("constructorId").t.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
df = df.merge(tm[["constructorId", "raceId", "team_avg_fin5"]], on=["constructorId", "raceId"], how="left")
df = df.sort_values(["raceId", "positionDisplayOrder"]).reset_index(drop=True)

gdc = df.groupby(["driverId", "circuitId"], sort=False)
df["drv_circuit_avg"] = gdc._fin.transform(lambda s: s.shift(1).expanding().mean())

# ---- qualifying gap to pole ----
q = rd("races-qualifying-results")
q = q[q.raceId.isin(df.raceId.unique())].copy()
q["quali_gap_pct"] = np.nan
for col in ["timeMillis", "q1Millis", "q2Millis", "q3Millis"]:
    seg = (q[col] / q.groupby("raceId")[col].transform("min") - 1) * 100
    q["quali_gap_pct"] = seg.where(q[col].notna(), q.quali_gap_pct)
df = df.merge(q[["raceId", "driverId", "quali_gap_pct"]].drop_duplicates(["raceId", "driverId"]), on=["raceId", "driverId"], how="left")

# ---- circuit overtaking (expanding mean over previous races at the circuit, full history) ----
allr = rd("races-race-results")[["raceId", "positionsGained"]].merge(rd("races")[["id", "circuitId"]], left_on="raceId", right_on="id")
pr = allr.assign(g=allr.positionsGained.clip(lower=0)).groupby(["raceId", "circuitId"]).g.sum().reset_index().sort_values("raceId")
pr["circuit_overtakes"] = pr.groupby("circuitId").g.transform(lambda s: s.shift(1).expanding().mean())
df = df.merge(pr[["raceId", "circuit_overtakes"]], on="raceId", how="left")

# ---- wet / dry ----
wx = pd.read_csv(WX)
wx["key"] = wx.year.astype(str) + "|" + wx.name.str.lower()
rk = races.merge(gp[["id", "fullName"]].rename(columns={"id": "g"}), left_on="grandPrixId", right_on="g")
rk["key"] = rk.year.astype(str) + "|" + rk.fullName.str.lower()
rk = rk.merge(wx[["key", "is_it_wet"]], on="key", how="left")
rk["wet"] = (rk.is_it_wet == "Wet").astype(int)
WET_2023_26 = {(2023, "monaco"), (2023, "netherlands"), (2024, "canada"), (2024, "great-britain"), (2024, "sao-paulo"),
               (2025, "australia"), (2025, "great-britain"), (2025, "belgium"), (2026, "bahrain"), (2026, "sao-paulo")}
late = rk.year >= 2023
rk.loc[late, "wet"] = [int((y, g) in WET_2023_26) for y, g in zip(rk.loc[late, "year"], rk.loc[late, "grandPrixId"])]
df = df.merge(rk[["id", "wet"]].rename(columns={"id": "raceId"}), on="raceId", how="left")

# ---- sensible fills for missing history (rookies, first visits, missing timing) ----
df["team_avg_fin5"] = df.team_avg_fin5.fillna(df.field_size * 0.75)          # new team: assume back half
df["drv_avg_fin5"] = df.drv_avg_fin5.fillna(df.team_avg_fin5)                 # rookie: use team form
df["drv_circuit_avg"] = df.drv_circuit_avg.fillna(df.drv_avg_fin5)            # first visit: use current form
df["drv_gain5"] = df.drv_gain5.fillna(0)
df["drv_dnf_rate"] = df.drv_dnf_rate.fillna(df[df.year >= 2014]._dnf.mean())
gap_by_grid = df.groupby(df.grid.clip(upper=22)).quali_gap_pct.transform("median")
df["quali_gap_pct"] = df.quali_gap_pct.fillna(gap_by_grid).clip(upper=7)
df["circuit_overtakes"] = df.circuit_overtakes.fillna(df.circuit_overtakes.median())

COLS = ["raceId", "year", "round", "grandPrixId", "circuitId", "driverId", "constructorId",
        "grid", "quali_gap_pct", "drv_avg_fin5", "team_avg_fin5", "drv_gain5", "drv_dnf_rate",
        "drv_circuit_avg", "circuit_overtakes", "wet", "grid_penalty",
        "positionText", "finished", "finish_pos", "top10", "field_size"]
out = df[df.year >= 2014][COLS].round(4)
out.to_csv(OUT, index=False)
print(out.shape, "| races:", out.raceId.nunique(), "| wet races:", out.groupby("raceId").wet.first().sum())
print(out.isna().sum()[out.isna().sum() > 0])
print(out[out.raceId == out.raceId.max()].head(6).to_string(index=False))
