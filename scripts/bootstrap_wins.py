"""Explain the paired bootstrap: share of 1,000 politician-resamples in which the combined model beats the baseline.
Refits models 1 and 3 with the hyper-parameters already chosen in results.json (no new tuning, no new choices).
Usage: .venv/bin/python -W ignore scripts/bootstrap_wins.py
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, str(Path(__file__).parent))
import run_experiments as E

def preds(train, test, res):
    thr = E.thresholds(train); ytr, yte = E.label(train, thr), E.label(test, thr); out = {}
    for key, kind in (("m1", "base"), ("m3", "comb")):
        t = res["models"][key]["tuning"]
        f = E.Feats(kind, t["max_features"], True).fit(train)
        p = E.lr(t["C"]).fit(f.transform(train), ytr).predict_proba(f.transform(test))[:, 1]
        out[key] = (p >= t["decision_threshold"]).astype(int)
    return yte, out

def wins(test, y, pr):
    rng = np.random.default_rng(E.SEED); pages = test["page"].values; up = np.unique(pages)
    by = {g: np.where(pages == g)[0] for g in up}; d = []
    for _ in range(E.N_BOOT):
        idx = np.concatenate([by[g] for g in rng.choice(up, len(up), replace=True)])
        d.append(E.f1_score(y[idx], pr["m3"][idx], zero_division=0) - E.f1_score(y[idx], pr["m1"][idx], zero_division=0))
    d = np.array(d)
    return {"f1_m1": round(E.f1_score(y, pr["m1"]), 3), "f1_m3": round(E.f1_score(y, pr["m3"]), 3),
            "resamples": len(d), "m3_better": int((d > 0).sum()), "m1_better": int((d < 0).sum()), "tie": int((d == 0).sum()),
            "ci95": [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]}

df, _ = E.load(); res = json.loads((E.OUT / "results.json").read_text())
tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=E.SEED).split(df, df["page"], df["textgroup"]))
out = {}
y, pr = preds(df.iloc[tr], df.iloc[te], res["main"]); out["main"] = wins(df.iloc[te], y, pr)
a, b = df[df.date < "2020-01-01"], df[df.date >= "2020-01-01"]; b = b[b.page.isin(a.page.unique())]
y, pr = preds(a, b, res["time_split"]); out["time_split"] = wins(b, y, pr)
(E.OUT / "bootstrap_wins.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
