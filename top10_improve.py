"""Improvement tests for the spec linear model (Model 1), walk-forward 2025+2026.

1. Drop-one test of each of the 10 predictors
2. Interactions so race-level variables can re-order drivers:
     grid x circuit_overtakes, grid x wet, grid x grid_penalty-free etc.
3. Training window (all since 2014 vs recent seasons only)
4. Blend of Model 1 (position) and Option B (top-10 probability)
5. How many top-10 misses are DNFs (unpredictable ceiling)

Usage: python top10_improve.py <f1_top10_dataset.csv> <out_dir>
"""
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(sys.argv[1])
OUT = sys.argv[2]
df = df[df.positionText != "TBD"].copy()
SPEC = ["grid", "quali_gap_pct", "drv_avg_fin5", "team_avg_fin5", "drv_gain5", "drv_dnf_rate",
        "drv_circuit_avg", "circuit_overtakes", "wet", "grid_penalty"]
df["grid_x_overtakes"] = df.grid * df.circuit_overtakes / 50
df["grid_x_wet"] = df.grid * df.wet
df["team_x_wet"] = df.team_avg_fin5 * df.wet
df["dnf_x_grid"] = df.drv_dnf_rate * (23 - df.grid)   # DNF risk matters more for front-runners
test_ids = sorted(df[df.year >= 2025].raceId.unique())


def run(feats, min_year=2014, kind="linear", collect=False):
    acc, maes, sq, misses = [], [], [], []
    for rid in test_ids:
        tr = df[(df.raceId < rid) & (df.year >= min_year)]
        te = df[df.raceId == rid].copy()
        f = tr[tr.finished]
        lin = LinearRegression().fit(f[feats], f.finish_pos)
        te["pos"] = lin.predict(te[feats])
        if kind == "blend":
            lg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(tr[feats], tr.top10)
            te["p"] = lg.predict_proba(te[feats])[:, 1]
            te["s"] = te.pos.rank() + (-te.p).rank()
        else:
            te["s"] = te.pos
        pred = te.nsmallest(10, "s")
        act = set(te[te.top10 == 1].driverId)
        acc.append(len(set(pred.driverId) & act) / 10)
        fin = te[te.finished]
        e = fin.pos - fin.finish_pos
        maes += list(e.abs()); sq += list(e ** 2)
        if collect:
            wrong = pred[~pred.driverId.isin(act)]
            misses += list(np.where(wrong.finished, "finished 11th or lower", "DNF"))
    out = {"top-10 accuracy": np.mean(acc), "MAE": np.mean(maes), "RMSE": np.sqrt(np.mean(sq))}
    return (out, misses) if collect else out


base, misses = run(SPEC, collect=True)
rows = [{"test": "Model 1 as specified (10 predictors)", **base}]
for f in SPEC:
    rows.append({"test": f"drop {f}", **run([x for x in SPEC if x != f])})
rows.append({"test": "+ grid x circuit_overtakes", **run(SPEC + ["grid_x_overtakes"])})
rows.append({"test": "+ grid x wet", **run(SPEC + ["grid_x_wet"])})
rows.append({"test": "+ team form x wet", **run(SPEC + ["team_x_wet"])})
rows.append({"test": "+ DNF rate x grid", **run(SPEC + ["dnf_x_grid"])})
ALLINT = SPEC + ["grid_x_overtakes", "grid_x_wet", "team_x_wet", "dnf_x_grid"]
rows.append({"test": "+ all 4 interactions", **run(ALLINT)})
for y in [2018, 2022]:
    rows.append({"test": f"train on {y}+ only", **run(SPEC, min_year=y)})
rows.append({"test": "blend linear + logistic ranks", **run(SPEC, kind="blend")})
r = pd.DataFrame(rows)
b = r.iloc[0]
r["acc chg (pts)"] = (r["top-10 accuracy"] - b["top-10 accuracy"]) * 100
r["MAE chg"] = r.MAE - b.MAE
slots = len(test_ids) * 10
print(f"{len(test_ids)} races, {slots} top-10 slots. 1 slot = {100 / slots:.2f} pts of accuracy.\n")
print(r.round(3).to_string(index=False))
m = pd.Series(misses).value_counts()
print(f"\nWhy predicted top-10 drivers missed (Model 1, {len(misses)} misses / {slots} slots):")
print(m.to_string())
r.to_csv(f"{OUT}/top10_improvement_tests.csv", index=False)
