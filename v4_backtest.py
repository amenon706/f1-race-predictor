"""v4 backtest: compare v2 vs v4 feature sets and podium-focused models.
Walk-forward over 2025 + 2026 (refit before every race on everything earlier).

Usage: python v4_backtest.py <features.pkl> <out_dir> [add | reg | pod | blend]
  (no mode)        compare v1, v2 and the v4 models
  add              add each new feature group to v2, one at a time
  reg|pod|blend    drop each feature group from v4, scored with that method
"""
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

df = pd.read_pickle(sys.argv[1])
OUT = sys.argv[2]
ABL = len(sys.argv) > 3

V2 = ["grid", "quali", "grid_drop", "drv_fin5", "drv_q5", "team_fin5", "team_q5", "avg_ot"]
GROUPS = {
    "weekend pace (quali gap, practice gap, sprint)": ["quali_gap_pct", "fp_gap_pct", "sprint_pos"],
    "recent form (weighted, podium/win rate)": ["drv_fin_ewm", "drv_q_ewm", "drv_podium10", "drv_win10"],
    "racecraft & reliability (places gained, DNF rate)": ["drv_gain10", "drv_dnf10"],
    "track history (avg finish at circuit)": ["drv_circuit_avg", "drv_circuit_n"],
    "profile (experience, age, champ position, teammate gap)": ["experience", "age", "champ_pos", "tm_gap_q5"],
}
V4 = V2 + [f for g in GROUPS.values() for f in g]

data = df[df.year >= 2014].copy()
test_ids = sorted(data[data.year >= 2025].raceId.unique())
P = dict(max_iter=300, learning_rate=0.05, max_depth=4, min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def run(feats, kinds=("reg", "pod", "win")):
    out = []
    for rid in test_ids:
        tr = data[data.raceId < rid]
        te = data[data.raceId == rid].copy()
        trf = tr[tr.finished]
        if "reg" in kinds:
            te["reg"] = HistGradientBoostingRegressor(**P).fit(trf[feats], trf.positionNumber).predict(te[feats])
        if "pod" in kinds:
            te["p_pod"] = HistGradientBoostingClassifier(**P).fit(tr[feats], tr.podium).predict_proba(te[feats])[:, 1]
        if "win" in kinds:
            te["p_win"] = HistGradientBoostingClassifier(**P).fit(tr[feats], tr.win).predict_proba(te[feats])[:, 1]
        out.append(te)
    return pd.concat(out)


def predicted_order(g, method):
    """Return driverIds in predicted finishing order."""
    if method == "reg":
        return list(g.sort_values("reg").driverId)
    if method == "pod":   # top 3 by podium probability, ordered by win probability; rest by regression
        top3 = g.nlargest(3, "p_pod").sort_values("p_win", ascending=False)
        rest = g[~g.driverId.isin(top3.driverId)].sort_values("reg")
        return list(top3.driverId) + list(rest.driverId)
    if method == "blend":  # average of regression rank and podium-probability rank
        s = g.reg.rank() + (-g.p_pod).rank()
        top3 = g.loc[s.nsmallest(3).index].sort_values("p_win", ascending=False)
        rest = g[~g.driverId.isin(top3.driverId)].assign(s=s).sort_values("s")
        return list(top3.driverId) + list(rest.driverId)


def score(bt, method):
    m = {"podium hits /3": [], "full podium (any order)": [], "exact podium order": [], "winner": [], "top-10 hits /10": [], "MAE": []}
    for rid, g in bt.groupby("raceId"):
        order = predicted_order(g, method)
        actual = list(g[g.positionNumber.notna()].sort_values("positionNumber").driverId)
        hits = len(set(order[:3]) & set(actual[:3]))
        m["podium hits /3"].append(hits)
        m["full podium (any order)"].append(hits == 3)
        m["exact podium order"].append(order[:3] == actual[:3])
        m["winner"].append(order[0] == actual[0])
        m["top-10 hits /10"].append(len(set(order[:10]) & set(actual[:10])))
        fin = [d for d in order if d in actual]  # predicted order among finishers
        m["MAE"].append(np.mean([abs(fin.index(d) - actual.index(d)) for d in actual]))
    return {k: np.mean(v) for k, v in m.items()}


if not ABL:
    rows = []
    bt2 = run(V2, kinds=("reg",))
    rows.append({"model": "v2 regression (current best)", **score(bt2, "reg")})
    bt4 = run(V4)
    rows.append({"model": "v4 regression", **score(bt4, "reg")})
    rows.append({"model": "v4 podium classifier", **score(bt4, "pod")})
    rows.append({"model": "v4 blend (regression + podium)", **score(bt4, "blend")})
    # grid baseline
    gb = data[data.raceId.isin(test_ids)].assign(reg=lambda d: d.grid)
    rows.insert(0, {"model": "v1 (grid order)", **score(gb, "reg")})
    summ = pd.DataFrame(rows)
    print(f"Walk-forward backtest: {len(test_ids)} races (2025 + 2026)\n")
    print(summ.round(3).to_string(index=False))
    summ.to_csv(f"{OUT}/v4_summary.csv", index=False)
    bt4.to_pickle(f"{OUT}/v4_bt.pkl")
    # 2026-only view for comparability with earlier numbers
    ids26 = set(data[data.year == 2026].raceId)
    print("\n2026 only:")
    r26 = [{"model": "v1 (grid order)", **score(gb[gb.raceId.isin(ids26)], "reg")},
           {"model": "v2 regression", **score(bt2[bt2.raceId.isin(ids26)], "reg")},
           {"model": "v4 regression", **score(bt4[bt4.raceId.isin(ids26)], "reg")},
           {"model": "v4 podium classifier", **score(bt4[bt4.raceId.isin(ids26)], "pod")},
           {"model": "v4 blend", **score(bt4[bt4.raceId.isin(ids26)], "blend")}]
    print(pd.DataFrame(r26).round(3).to_string(index=False))
elif sys.argv[3] == "add":
    rows = []
    for name, feats in [("v2", V2)] + [("v2 + " + g, V2 + f) for g, f in GROUPS.items()]:
        bt = run(feats)
        for meth in ["reg", "pod", "blend"]:
            rows.append({"features": name, "method": meth, **score(bt, meth)})
    a = pd.DataFrame(rows)
    print(a.round(3).to_string(index=False))
    a.to_csv(f"{OUT}/v4_forward.csv", index=False)
else:
    rows = [{"dropped group": "(none - full v4)", **score(run(V4), sys.argv[3])}]
    for gname, gf in GROUPS.items():
        feats = [f for f in V4 if f not in gf]
        rows.append({"dropped group": gname, **score(run(feats), sys.argv[3])})
    a = pd.DataFrame(rows)
    print(f"Ablation ({sys.argv[3]} method): drop one group at a time\n")
    print(a.round(3).to_string(index=False))
    a.to_csv(f"{OUT}/v4_ablation.csv", index=False)
