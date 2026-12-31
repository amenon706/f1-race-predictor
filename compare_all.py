"""Run every model built in this project on the same races (2025 + 2026, walk-forward:
refit before each race on all earlier races) and save predicted order vs actual result.

Usage: python compare_all.py <v4_feats.pkl> <f1_top10_dataset.csv> <f1db_dir> <out_dir>
"""
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

V4P, SPECP, D, OUT = sys.argv[1:5]
v4 = pd.read_pickle(V4P)
v4 = v4[(v4.year >= 2014) & (v4.positionText != "TBD")].copy()
spec = pd.read_csv(SPECP)
SPEC = ["grid", "quali_gap_pct", "drv_avg_fin5", "team_avg_fin5", "drv_gain5", "drv_dnf_rate",
        "drv_circuit_avg", "circuit_overtakes", "wet", "grid_penalty"]
s_cols = [c for c in SPEC if c != "grid"]
df = v4.merge(spec[["raceId", "driverId"] + s_cols].rename(columns={c: "s_" + c for c in s_cols}),
              on=["raceId", "driverId"], how="left")
df["s_grid"] = df.grid
SPEC_S = ["s_" + c for c in SPEC]
df["top10"] = (df.positionNumber <= 10).astype(int)

# v3 feature: team share of season points before the race
tp = df.groupby(["year", "raceId", "constructorId"]).points.sum().reset_index().sort_values("raceId")
tp["cum_team"] = tp.groupby(["year", "constructorId"]).points.transform(lambda s: s.shift(1).cumsum())
tot = tp.groupby(["year", "raceId"]).points.sum().groupby(level=0).transform(lambda s: s.shift(1).cumsum()).rename("cum_all").reset_index()
tp = tp.merge(tot, on=["year", "raceId"])
tp["team_season_share"] = tp.cum_team / tp.cum_all.replace(0, np.nan)
df = df.merge(tp[["raceId", "constructorId", "team_season_share"]], on=["raceId", "constructorId"], how="left")
# v1 feature: wet flag from spec data (same labels)
df["wet"] = df.s_wet.fillna(0)

V1 = ["grid", "wet", "avg_ot"]
V2 = ["grid", "quali", "grid_drop", "drv_fin5", "drv_q5", "team_fin5", "team_q5", "avg_ot"]
V3 = V2 + ["team_season_share", "tm_gap_q5"]
V4 = V2 + ["quali_gap_pct", "fp_gap_pct", "sprint_pos", "drv_fin_ewm", "drv_q_ewm", "drv_podium10", "drv_win10",
           "drv_gain10", "drv_dnf10", "drv_circuit_avg", "drv_circuit_n", "experience", "age", "champ_pos", "tm_gap_q5"]
PRE = ["drv_fin5", "drv_q5", "team_fin5", "team_q5", "avg_ot"]
G = lambda leaf=40: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=4, min_samples_leaf=leaf,
                                                  l2_regularization=1.0, random_state=0)

MODELS = {  # name: (kind, features, short description)
    "Grid order (baseline)": ("grid", [], "Finish = starting position"),
    "v1 linear": ("lin", V1, "Original: grid, wet, circuit overtakes"),
    "v2 linear": ("lin", V2, "Grid, quali, penalty drop, 5-race driver & team form"),
    "v2 gradient boosting": ("gbm", V2, "Same variables as v2, non-linear"),
    "v3 gradient boosting": ("gbm", V3, "v2 + constructors' points share + teammate gap"),
    "v4 gradient boosting": ("gbm", V4, "v2 + 15 extra driver variables"),
    "Top-3 tuned GBM": ("gbm80", V2, "v2 tuned for podium picks"),
    "Pre-qualifying (form only)": ("gbm", PRE, "No grid or qualifying info"),
    "Spec Model 1 (linear)": ("lin", SPEC_S, "spec predictors, linear"),
    "Spec Option B (logistic)": ("logit", SPEC_S, "spec predictors, P(top 10)"),
    "Spec gradient boosting": ("gbm80", SPEC_S, "Same 10 predictors, non-linear"),
}

test_ids = sorted(df[df.year >= 2025].raceId.unique())
preds = []
for rid in test_ids:
    tr, te = df[df.raceId < rid], df[df.raceId == rid].copy()
    trf = tr[tr.finished]
    for name, (kind, feats, _) in MODELS.items():
        if kind == "grid":
            s = te.grid.values.astype(float)
        elif kind == "lin":
            med = trf[feats].median()
            s = LinearRegression().fit(trf[feats].fillna(med), trf.positionNumber).predict(te[feats].fillna(med))
        elif kind == "gbm":
            s = G().fit(trf[feats], trf.positionNumber).predict(te[feats])
        elif kind == "gbm80":
            s = G(80).fit(trf[feats], trf.positionNumber).predict(te[feats])
        elif kind == "logit":
            med = tr[feats].median()
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
            s = -m.fit(tr[feats].fillna(med), tr.top10).predict_proba(te[feats].fillna(med))[:, 1]
        te[name] = s
    preds.append(te)
P = pd.concat(preds)

drv = pd.read_csv(f"{D}/f1db-drivers.csv")[["id", "lastName"]].rename(columns={"id": "driverId", "lastName": "driver"})
P = P.merge(drv, on="driverId", how="left")

# ---- metrics: predicted ORDER vs actual result (same yardstick for every model) ----
rows, per_race, cal = [], [], []
for name, (kind, feats, desc) in MODELS.items():
    acc, pod, win, err = [], [], [], []
    for rid, g in P.groupby("raceId"):
        g = g.copy()
        g["pr"] = g[name].rank(method="first")
        act10 = set(g[g.top10 == 1].driverId)
        hits10 = len(set(g[g.pr <= 10].driverId) & act10)
        acc.append(hits10 / 10)
        pod.append(len(set(g[g.pr <= 3].driverId) & set(g[g.positionNumber <= 3].driverId)))
        win.append(g.loc[g.pr == 1, "positionNumber"].iloc[0] == 1)
        f = g[g.finished].copy()
        f["pr_f"] = f[name].rank(method="first")  # predicted order among finishers
        err += list((f.pr_f - f.positionNumber).abs())
        per_race.append({"model": name, "raceId": rid, "year": int(g.year.iloc[0]), "round": int(g["round"].iloc[0]),
                         "gp": g.grandPrixId.iloc[0], "top10_hits": hits10})
        for _, rr in f.iterrows():
            cal.append({"model": name, "pred_pos": int(rr.pr_f), "actual": int(rr.positionNumber)})
    rows.append({"model": name, "description": desc, "top10_acc": np.mean(acc), "mae": np.mean(err),
                 "rmse": float(np.sqrt(np.mean(np.square(err)))), "podium_hits": np.mean(pod), "winner": np.mean(win)})
S = pd.DataFrame(rows).sort_values(["top10_acc", "mae"], ascending=[False, True])
R = pd.DataFrame(per_race)
C = pd.DataFrame(cal).groupby(["model", "pred_pos"]).actual.agg(["mean", "size"]).reset_index()
C = C[C.pred_pos <= 20]

print(S.round(3).to_string(index=False))
S.to_csv(f"{OUT}/all_models_summary.csv", index=False)
R.to_csv(f"{OUT}/all_models_per_race.csv", index=False)
C.to_csv(f"{OUT}/all_models_pred_vs_actual.csv", index=False)

# example race: latest in the data, predicted order of each model vs actual
br = P[P.raceId == test_ids[-1]].copy()
ex = {"race": f"{int(br.year.iloc[0])} {br.grandPrixId.iloc[0]}", "actual": list(br[br.finished].sort_values("positionNumber").driver.head(10)),
      "dnf": list(br[~br.finished].driver), "grid": list(br.sort_values("grid").driver.head(10)), "models": {}}
for name in MODELS:
    ex["models"][name] = list(br.sort_values(name).driver.head(10))
json.dump(ex, open(f"{OUT}/all_models_example_race.json", "w"), ensure_ascii=False, indent=1)
print("\nExample race actual top 10:", ex["actual"])
