"""Top-10 models to spec, walk-forward over 2025 + 2026 (refit before every race on all earlier races).

  Model 1   : linear regression on finishing position (spec Option A), top 10 = 10 best predictions
  Option B  : logistic regression on top-10 (1/0), top 10 = 10 highest probabilities
Metrics (spec): MAE and RMSE of predicted finishing position (classified finishers),
                top-10 accuracy = share of predicted top 10 who actually finished top 10.

Usage: python top10_models.py <f1_top10_dataset.csv> <v4_feats.pkl (for v2 benchmark)> <out_dir> [ablation]
"""
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(sys.argv[1])
OUT = sys.argv[3]
df = df[df.positionText != "TBD"].copy()
df["pos_or_last"] = df.finish_pos.fillna(df.field_size)  # DNF counted as last
SPEC = ["grid", "quali_gap_pct", "drv_avg_fin5", "team_avg_fin5", "drv_gain5", "drv_dnf_rate",
        "drv_circuit_avg", "circuit_overtakes", "wet", "grid_penalty"]
test_ids = sorted(df[df.year >= 2025].raceId.unique())


def predict(kind, feats, tr, te):
    """Return a score where LOWER = better expected finish."""
    if kind == "linear_finishers":
        f = tr[tr.finished]
        return LinearRegression().fit(f[feats], f.finish_pos).predict(te[feats])
    if kind == "linear_dnf_last":
        return LinearRegression().fit(tr[feats], tr.pos_or_last).predict(te[feats])
    if kind == "logistic":
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        return -m.fit(tr[feats], tr.top10).predict_proba(te[feats])[:, 1]
    if kind == "gbm":
        f = tr[tr.finished]
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=4, min_samples_leaf=80,
                                             l2_regularization=1.0, random_state=0).fit(f[feats], f.finish_pos).predict(te[feats])
    if kind == "grid":
        return te.grid.values.astype(float)


def evaluate(kind, feats, frame=df):
    maes, sq, acc, n_le10 = [], [], [], []
    for rid in test_ids:
        tr, te = frame[frame.raceId < rid], frame[frame.raceId == rid].copy()
        te["s"] = predict(kind, feats, tr, te)
        top_pred = set(te.nsmallest(10, "s").driverId)
        top_act = set(te[te.top10 == 1].driverId)
        acc.append(len(top_pred & top_act) / 10)
        if kind != "logistic":
            f = te[te.finished]
            err = f.s - f.finish_pos
            maes += list(err.abs()); sq += list(err ** 2)
            n_le10.append((te.s <= 10.5).sum())
    out = {"top-10 accuracy": np.mean(acc)}
    if maes:
        out.update({"MAE": np.mean(maes), "RMSE": np.sqrt(np.mean(sq)), "drivers predicted <=10 (raw)": np.mean(n_le10)})
    return out


if len(sys.argv) > 4 and sys.argv[4] == "ablation":
    kind = sys.argv[5]
    rows = [{"dropped": "(none - all 10)", **evaluate(kind, SPEC)}]
    for f in SPEC:
        rows.append({"dropped": f, **evaluate(kind, [x for x in SPEC if x != f])})
    a = pd.DataFrame(rows)
    a["change in top-10 acc (pts)"] = (a["top-10 accuracy"] - a["top-10 accuracy"].iloc[0]) * 100
    print(f"Drop-one test, {kind}:\n", a.round(4).to_string(index=False))
    a.to_csv(f"{OUT}/top10_ablation_{kind}.csv", index=False)
    sys.exit()

rows = []
rows.append({"model": "Baseline: finish = grid position", **evaluate("grid", [])})
# previous best (v2 GBM) on its own feature table, same races
v4 = pd.read_pickle(sys.argv[2])
v4 = v4[(v4.year >= 2014) & (v4.positionText != "TBD")].rename(columns={"positionNumber": "finish_pos"})
v4["top10"] = (v4.finish_pos <= 10).astype(int)
V2 = ["grid", "quali", "grid_drop", "drv_fin5", "drv_q5", "team_fin5", "team_q5", "avg_ot"]
rows.append({"model": "Previous best: v2 gradient boosting", **evaluate("gbm", V2, v4)})
rows.append({"model": "Model 1: linear, 10 spec predictors (finishers)", **evaluate("linear_finishers", SPEC)})
rows.append({"model": "Model 1b: linear, 10 spec predictors (DNF = last)", **evaluate("linear_dnf_last", SPEC)})
rows.append({"model": "Option B: logistic on top-10, 10 spec predictors", **evaluate("logistic", SPEC)})
rows.append({"model": "Extra: gradient boosting, 10 spec predictors", **evaluate("gbm", SPEC)})
s = pd.DataFrame(rows)
print(f"Walk-forward test: {len(test_ids)} races (2025 + 2026)\n")
print(s.round(3).to_string(index=False))
s.to_csv(f"{OUT}/top10_model_comparison.csv", index=False)

# standardized coefficients of Model 1 trained on everything through the latest race
f = df[df.finished]
X = (f[SPEC] - f[SPEC].mean()) / f[SPEC].std()
lr = LinearRegression().fit(X, f.finish_pos)
raw = LinearRegression().fit(f[SPEC], f.finish_pos)
coef = pd.DataFrame({"predictor": SPEC, "raw coef (places per unit)": raw.coef_, "standardized (places per 1 SD)": lr.coef_})
print("\nModel 1 coefficients (trained 2014 -> latest race in the dataset), intercept", round(raw.intercept_, 3))
print(coef.sort_values("standardized (places per 1 SD)", key=abs, ascending=False).round(3).to_string(index=False))
coef.to_csv(f"{OUT}/top10_linear_coefficients.csv", index=False)
