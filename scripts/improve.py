"""Improvement experiment (declared exploratory, sec. 5): richer text representations for the combined model.

Selection uses 5-fold CV on the TRAINING data only; the frozen test set is scored once, for the chosen
variant only. Every variant tried is logged with its CV score. Also: stability of discriminative words
across the 5 CV folds (how often each top word re-appears).

Usage: .venv/bin/python -W ignore scripts/improve.py
"""
import json, sys
from pathlib import Path
import numpy as np, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, str(Path(__file__).parent))
import run_experiments as E

VARIANTS = {
    "words_1gram (original)": dict(analyzer="word", ngram_range=(1, 1)),
    "words_1-2gram": dict(analyzer="word", ngram_range=(1, 2)),
    "chars_2-5": dict(analyzer="char_wb", ngram_range=(2, 5)),
    "words_1-2gram + chars_2-5": "both",
}

class FeatsV(E.Feats):
    def __init__(self, kind, maxf=None, do_clean=True, variant=None):
        super().__init__(kind, maxf, do_clean); self.variant = variant
    def _vec(self, spec):
        if spec.get("analyzer") == "word":
            return TfidfVectorizer(min_df=5, max_features=self.maxf, token_pattern=r"(?u)\b\w\w+\b", **spec)
        return TfidfVectorizer(min_df=5, max_features=self.maxf, sublinear_tf=True, **spec)
    def fit(self, d):
        cat, num = self._base_raw(d)
        self.ohe = E.OneHotEncoder(handle_unknown="ignore").fit(cat); self.sc = E.StandardScaler().fit(num)
        docs = d["text"].map(E.clean)
        specs = [VARIANTS["words_1-2gram"], VARIANTS["chars_2-5"]] if self.variant == "both" else [self.variant]
        self.vecs = [self._vec(s).fit(docs) for s in specs]
        return self
    def transform(self, d):
        cat, num = self._base_raw(d)
        docs = d["text"].map(E.clean)
        return sp.hstack([self.ohe.transform(cat), sp.csr_matrix(self.sc.transform(num))] + [v.transform(docs) for v in self.vecs]).tocsr()

def tune_variant(train, variant, grid_C=(0.1, 1.0, 10.0)):
    folds = E.cv_folds(train); best = None
    for C in grid_C:
        P, Y = [], []
        for tr, va in folds:
            a, b = train.iloc[tr], train.iloc[va]; thr = E.thresholds(a)
            f = FeatsV("comb", None, True, variant).fit(a)
            m = E.lr(C).fit(f.transform(a), E.label(a, thr))
            P.append(m.predict_proba(f.transform(b))[:, 1]); Y.append(E.label(b, thr))
        P, Y = np.concatenate(P), np.concatenate(Y)
        cand = np.unique(np.quantile(P, np.linspace(0.5, 0.995, 200)))
        f1s = [E.f1_score(Y, P >= c, zero_division=0) for c in cand]
        rec = {"C": C, "cv_pr_auc": float(E.average_precision_score(Y, P)), "cv_f1": float(max(f1s)), "cut": float(cand[int(np.argmax(f1s))])}
        if best is None or rec["cv_f1"] > best["cv_f1"]: best = rec
    return best

def word_stability(train, C, top=20):
    """How many of the 5 CV folds put each word among the top-20 in its direction (combined model, original words)."""
    counts = {"viral": {}, "non_viral": {}}
    for tr, _ in E.cv_folds(train):
        a = train.iloc[tr]; f = E.Feats("comb", None, True).fit(a)
        m = E.lr(C).fit(f.transform(a), E.label(a, E.thresholds(a)))
        vocab = f.tf.get_feature_names_out(); coef = m.coef_[0][-len(vocab):]; o = np.argsort(coef)
        for w in vocab[o[::-1][:top]]: counts["viral"][w] = counts["viral"].get(w, 0) + 1
        for w in vocab[o[:top]]: counts["non_viral"][w] = counts["non_viral"].get(w, 0) + 1
    return counts

def main():
    df, _ = E.load()
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=E.SEED)
    tr_idx, te_idx = next(sgk.split(df, df["page"], df["textgroup"]))
    train, test = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
    res = json.loads((E.OUT / "results.json").read_text())
    assert len(test) == res["main"]["n_test"]
    out = {"variants_cv": {}}
    for name, spec in VARIANTS.items():
        out["variants_cv"][name] = tune_variant(train, spec); print(name, out["variants_cv"][name], flush=True)
    chosen = max(out["variants_cv"], key=lambda k: out["variants_cv"][k]["cv_f1"])
    out["chosen"] = chosen; b = out["variants_cv"][chosen]
    thr = E.thresholds(train); ytr, yte = E.label(train, thr), E.label(test, thr)
    f = FeatsV("comb", None, True, VARIANTS[chosen]).fit(train)
    m = E.lr(b["C"]).fit(f.transform(train), ytr)
    p = m.predict_proba(f.transform(test))[:, 1]
    out["test_chosen"] = E.metrics(yte, p, b["cut"])
    # paired CI vs baseline (model 1) and vs original combined (model 3), bootstrap by politician
    import pandas as pd
    pr = pd.read_csv(E.OUT / "test_predictions_main.csv", dtype={"Post_ID": "string"})
    assert (pr["Post_ID"].values == test["Post_ID"].values).all()
    preds = {"m1": pr["p_m1"].values, "m3": pr["p_m3"].values, "m3plus": p}
    cuts = {"m1": res["main"]["models"]["m1"]["tuning"]["decision_threshold"], "m3": res["main"]["models"]["m3"]["tuning"]["decision_threshold"], "m3plus": b["cut"]}
    rng = np.random.default_rng(E.SEED); pages = test["page"].values; up = np.unique(pages)
    idx_by = {g: np.where(pages == g)[0] for g in up}; d1, d3 = [], []
    for _ in range(E.N_BOOT):
        idx = np.concatenate([idx_by[g] for g in rng.choice(up, len(up), replace=True)]); yy = yte[idx]
        f1 = {k: E.f1_score(yy, preds[k][idx] >= cuts[k], zero_division=0) for k in preds}
        d1.append(f1["m3plus"] - f1["m1"]); d3.append(f1["m3plus"] - f1["m3"])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out["ci_politician_diff"] = {"m3plus_minus_m1": ci(d1), "m3plus_minus_m3": ci(d3)}
    out["n_variants_tried"] = len(VARIANTS)
    out["word_stability"] = word_stability(train, res["main"]["models"]["m3"]["tuning"]["C"])
    (E.OUT / "improve.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: out[k] for k in ("chosen", "test_chosen", "ci_politician_diff")}, ensure_ascii=False, indent=1))
    st = out["word_stability"]
    for k in st: print(k, sorted(st[k].items(), key=lambda x: -x[1])[:25])

if __name__ == "__main__":
    main()
