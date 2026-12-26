"""Paired bootstrap for the run without text cleaning (article sec. 5.3):
CI of (no-cleaning combined model - baseline) and (no-cleaning - cleaned combined model), resampling politicians.
Uses the settings already chosen in results/results.json. Run after run_experiments.py.
Usage: python scripts/noclean_diff.py
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, str(Path(__file__).parent))
import run_experiments as E

df, _ = E.load(); res = json.loads((E.OUT / "results.json").read_text())
tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=E.SEED).split(df, df["page"], df["textgroup"]))
train, test = df.iloc[tr], df.iloc[te]
thr = E.thresholds(train); ytr, yte = E.label(train, thr), E.label(test, thr)
t = res["no_cleaning"]["models"]["m3"]["tuning"]
f = E.Feats("comb", t["max_features"], False).fit(train)
pn = (E.lr(t["C"]).fit(f.transform(train), ytr).predict_proba(f.transform(test))[:, 1] >= t["decision_threshold"]).astype(int)
pr = pd.read_csv(E.OUT / "test_predictions_main.csv", dtype={"Post_ID": "string"})
assert (pr["Post_ID"].values == test["Post_ID"].values).all()
p1, p3 = pr["pred_m1"].values, pr["pred_m3"].values
rng = np.random.default_rng(E.SEED); pages = test["page"].values; up = np.unique(pages)
by = {g: np.where(pages == g)[0] for g in up}; a, b = [], []
for _ in range(E.N_BOOT):
    i = np.concatenate([by[g] for g in rng.choice(up, len(up), replace=True)]); y = yte[i]
    fn = E.f1_score(y, pn[i], zero_division=0)
    a.append(fn - E.f1_score(y, p1[i], zero_division=0)); b.append(fn - E.f1_score(y, p3[i], zero_division=0))
ci = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
out = {"noclean_minus_m1": ci(a), "noclean_minus_m3clean": ci(b)}
(E.OUT / "noclean_diff.json").write_text(json.dumps(out)); print(out)
