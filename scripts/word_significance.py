"""Significance of discriminative words (sec. 5), as the lecturer asked: model weight != statistical significance.

For the top-20 words in each direction of the combined model (model 3, main split), test on the TRAINING data
whether the share of viral posts among posts that contain the word differs from posts that do not
(Fisher's exact test, two-sided), with Holm correction for the 40 tests. Also reports CV-fold stability
(from improve.json) when available.

Usage: .venv/bin/python -W ignore scripts/word_significance.py
"""
import json, re, sys
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, str(Path(__file__).parent))
import run_experiments as E

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj

def main():
    df, _ = E.load()
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=E.SEED)
    tr_idx, _ = next(sgk.split(df, df["page"], df["textgroup"]))
    train = df.iloc[tr_idx].copy()
    y = E.label(train, E.thresholds(train))
    tokens = train["text"].map(E.clean).map(lambda t: set(re.findall(r"(?u)\b\w\w+\b", t.lower())))
    res = json.loads((E.OUT / "results.json").read_text())
    stab = {}
    imp = E.OUT / "improve.json"
    if imp.exists():
        stab = json.loads(imp.read_text()).get("word_stability", {})
    rows = []
    for direction in ("viral", "non_viral"):
        for w, coef in res["top_words"][direction]:
            has = tokens.map(lambda s: w in s).values
            a, b = int((has & (y == 1)).sum()), int((has & (y == 0)).sum())
            c, d = int((~has & (y == 1)).sum()), int((~has & (y == 0)).sum())
            odds, p = fisher_exact([[a, b], [c, d]])
            rows.append({"word": w, "direction": direction, "weight": round(coef, 3), "posts_with_word": a + b,
                         "viral_pct_with": round(100 * a / max(a + b, 1), 1), "viral_pct_without": round(100 * c / max(c + d, 1), 1),
                         "odds_ratio": round(float(odds), 2) if np.isfinite(odds) else None, "p": float(p),
                         "folds_in_top20": stab.get(direction, {}).get(w)})
    adj = holm([r["p"] for r in rows])
    for r, q in zip(rows, adj):
        r["p_holm"] = float(q); r["significant_holm_05"] = bool(q < 0.05)
    out = {"n_train": len(train), "viral_train": int(y.sum()), "n_tests": len(rows), "test": "Fisher exact, two-sided; Holm correction", "words": rows}
    (E.OUT / "word_significance.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for r in rows:
        print(f"{r['direction']:9} {r['word']:12} n={r['posts_with_word']:4} viral% {r['viral_pct_with']:5} vs {r['viral_pct_without']:4}  p_holm={r['p_holm']:.4f} {'*' if r['significant_holm_05'] else ''} folds={r['folds_in_top20']}")
    print("significant:", sum(r["significant_holm_05"] for r in rows), "of", len(rows))

if __name__ == "__main__":
    main()
