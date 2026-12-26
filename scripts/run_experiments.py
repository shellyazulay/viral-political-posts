"""Results-stage experiments (article sec. 5), exactly as designed in sec. 4.

Usage: .venv/bin/python scripts/run_experiments.py [--quick]
Outputs: results/ (metrics JSON, predictions CSV, experiment log, env lock).
Seed 0 everywhere. Raw CSV is read-only.
"""
import json, re, sys, time, platform, subprocess, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/AllPosts201811_202003.csv"
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
SEED = 0
QUICK = "--quick" in sys.argv
GRID_C = [0.1, 1.0] if QUICK else [0.01, 0.1, 1.0, 10.0]
GRID_MAXF = [None] if QUICK else [2000, 5000, None]
N_BOOT = 200 if QUICK else 1000
LOG = []

# ---------------- data ----------------
def load():
    df = pd.read_csv(RAW, dtype={"Post_ID": "string"})
    n_raw = len(df)
    df["comments"] = pd.to_numeric(df["Number_of_comments"].astype(str).str.replace(",", ""), errors="raise")
    df["date"] = pd.to_datetime(df["Date"], format="%b %d, %Y @ %H:%M:%S.%f")
    df["text"] = df["Data"].fillna("").astype(str)
    df = df[df["text"].str.strip() != "No Text"].copy()
    n_after_text = len(df)
    # From 3.3.2020 (the day after election day) every post has 0 comments: counts were not collected.
    # Lecturer's feedback on Methods: exclude March 2020 or shorten the period -> keep posts up to 2.3.2020.
    CUTOFF = pd.Timestamp("2020-03-03")
    df = df[df["date"] < CUTOFF].copy()
    n_after = len(df)
    df["page"] = df["PageName"].astype(str)
    # identical text = same text after trimming and collapsing whitespace (same rule as audit_data.py)
    df["textgroup"] = df.groupby(df["text"].str.strip().str.replace(r"\s+", " ", regex=True)).ngroup()
    df = df.reset_index(drop=True)
    funnel = {"raw": n_raw, "excluded_no_text": n_raw - n_after_text, "after_text": n_after_text,
              "excluded_after_2020_03_02": n_after_text - n_after, "analysis": n_after,
              "zero_comment_posts_left": int((df.comments == 0).sum()), "date_max": str(df.date.max()),
              "pages": int(df.page.nunique()),
              "dup_text_extra_rows": int(n_after - df.textgroup.nunique()),
              "dup_text_groups": int((df.groupby("textgroup").size() > 1).sum())}
    return df, funnel

URL = re.compile(r"https?://\S+|www\.\S+")
PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)
# Hebrew acronyms are written with a gershayim/quote between letters (לע"מ, צה"ל, יו"ר): join them into one
# word BEFORE punctuation removal, otherwise they split into fragments such as "לע" (fix logged 19.12.26).
ACRONYM = re.compile(r"(?<=[\u05D0-\u05EA])[\"\u05F4\u201C\u201D](?=[\u05D0-\u05EA])")
def clean(t):  # sec 4.3: remove links and punctuation (acronyms kept as one word)
    return re.sub(r"\s+", " ", PUNCT.sub(" ", ACRONYM.sub("", URL.sub(" ", t)))).strip()

def thresholds(train):  # per-politician p95 on TRAIN only
    return train.groupby("page")["comments"].quantile(0.95)

def label(df, thr):  # viral = strictly above own politician's p95 (">" as written in 4.3)
    t = df["page"].map(thr)
    return (df["comments"] > t).astype(int).values

# ---------------- features ----------------
class Feats:
    def __init__(self, kind, maxf=None, do_clean=True):
        self.kind, self.maxf, self.do_clean = kind, maxf, do_clean
    def _base_raw(self, d):
        txt = d["text"]
        return (d[["page"]].assign(hour=d.date.dt.hour.astype(str), wd=d.date.dt.dayofweek.astype(str)),
                np.c_[np.log1p(txt.str.split().str.len().fillna(0)), txt.str.count("!"), txt.str.count(r"\?")])
    def fit(self, d):
        if self.kind in ("base", "comb"):
            cat, num = self._base_raw(d)
            self.ohe = OneHotEncoder(handle_unknown="ignore").fit(cat)
            self.sc = StandardScaler().fit(num)
        if self.kind in ("text", "comb"):
            docs = d["text"].map(clean) if self.do_clean else d["text"]
            self.tf = TfidfVectorizer(min_df=5, max_features=self.maxf, token_pattern=r"(?u)\b\w\w+\b" if self.do_clean else r"(?u)\S+")
            self.tf.fit(docs)
        return self
    def transform(self, d):
        parts = []
        if self.kind in ("base", "comb"):
            cat, num = self._base_raw(d)
            parts += [self.ohe.transform(cat), sp.csr_matrix(self.sc.transform(num))]
        if self.kind in ("text", "comb"):
            docs = d["text"].map(clean) if self.do_clean else d["text"]
            parts.append(self.tf.transform(docs))
        return sp.hstack(parts).tocsr()

def lr(C):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=5000, solver="liblinear", random_state=SEED)

# ---------------- CV tuning on TRAIN only ----------------
def cv_folds(train):
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return list(sgk.split(train, train["page"], train["textgroup"]))

def tune(train, kind, do_clean=True):
    folds = cv_folds(train)
    grid = [(C, mf) for C in GRID_C for mf in (GRID_MAXF if kind != "base" else [None])]
    best = None
    for C, mf in grid:
        oof_p, oof_y, fold_f1 = [], [], []
        for tr, va in folds:
            a, b = train.iloc[tr], train.iloc[va]
            thr = thresholds(a)  # threshold recomputed inside each fold
            ya, yb = label(a, thr), label(b, thr)
            f = Feats(kind, mf, do_clean).fit(a)
            m = lr(C).fit(f.transform(a), ya)
            p = m.predict_proba(f.transform(b))[:, 1]
            oof_p.append(p); oof_y.append(yb)
            fold_f1.append(f1_score(yb, p >= 0.5, zero_division=0))
        P, Y = np.concatenate(oof_p), np.concatenate(oof_y)
        ap = average_precision_score(Y, P)
        rec = {"C": C, "max_features": mf, "cv_pr_auc": ap, "fold_f1": fold_f1, "P": P, "Y": Y}
        if best is None or ap > best["cv_pr_auc"]:
            best = rec
    # decision threshold chosen on out-of-fold predictions (training data only)
    cand = np.unique(np.quantile(best["P"], np.linspace(0.5, 0.995, 200)))
    f1s = [f1_score(best["Y"], best["P"] >= c, zero_division=0) for c in cand]
    best["decision_threshold"] = float(cand[int(np.argmax(f1s))])
    best["cv_f1_at_threshold"] = float(max(f1s))
    # fold spread at the chosen threshold
    sizes = np.cumsum([0] + [len(va) for _, va in folds])
    best["fold_f1_at_threshold"] = [float(f1_score(best["Y"][sizes[i]:sizes[i+1]], best["P"][sizes[i]:sizes[i+1]] >= best["decision_threshold"], zero_division=0)) for i in range(5)]
    for k in ("P", "Y", "fold_f1"): best.pop(k)
    return best

# ---------------- evaluation ----------------
def metrics(y, p, cut):
    yhat = (p >= cut).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"f1": f1_score(y, yhat, zero_division=0), "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat, zero_division=0), "pr_auc": average_precision_score(y, p),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}

def boot(test, y, preds, cuts, unit):
    rng = np.random.default_rng(SEED)
    if unit == "politician":
        pages = test["page"].values; up = np.unique(pages)
        idx_by = {g: np.where(pages == g)[0] for g in up}
    out = {k: {"f1": [], "pr_auc": []} for k in preds}; diff = {"f1": [], "pr_auc": []}
    for _ in range(N_BOOT):
        if unit == "politician":
            idx = np.concatenate([idx_by[g] for g in rng.choice(up, len(up), replace=True)])
        else:
            idx = rng.integers(0, len(y), len(y))
        yy = y[idx]
        if yy.sum() == 0: continue
        r = {}
        for k in preds:
            pp = preds[k][idx]
            r[k] = (f1_score(yy, pp >= cuts[k], zero_division=0), average_precision_score(yy, pp))
            out[k]["f1"].append(r[k][0]); out[k]["pr_auc"].append(r[k][1])
        if "m1" in r and "m3" in r:
            diff["f1"].append(r["m3"][0] - r["m1"][0]); diff["pr_auc"].append(r["m3"][1] - r["m1"][1])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None
    return {k: {m: ci(v[m]) for m in v} for k, v in out.items()} | {"diff_m3_m1": {m: ci(v) for m, v in diff.items()}}

def run(name, train, test, do_clean=True, kinds=("base", "text", "comb")):
    t0 = time.time()
    thr = thresholds(train)
    ytr, yte = label(train, thr), label(test, thr)
    res = {"name": name, "n_train": len(train), "n_test": len(test), "pages_train": int(train.page.nunique()),
           "pages_test": int(test.page.nunique()), "viral_train": int(ytr.sum()), "viral_test": int(yte.sum()),
           "prevalence_test": float(yte.mean()), "models": {}}
    preds, cuts, fitted = {}, {}, {}
    # model 0: majority class (never viral); score = constant prior
    p0 = np.full(len(test), ytr.mean())
    res["models"]["m0"] = metrics(yte, p0, 1.1) | {"pr_auc": float(yte.mean())}
    for key, kind in zip(("m1", "m2", "m3"), ("base", "text", "comb")):
        if kind not in kinds: continue
        best = tune(train, kind, do_clean)
        f = Feats(kind, best["max_features"], do_clean).fit(train)
        m = lr(best["C"]).fit(f.transform(train), ytr)
        p = m.predict_proba(f.transform(test))[:, 1]
        preds[key], cuts[key], fitted[key] = p, best["decision_threshold"], (f, m)
        res["models"][key] = metrics(yte, p, cuts[key]) | {"tuning": best}
        LOG.append({"run_id": f"{name}-{key}", "date": dt.date.today().isoformat(),
                    "data": f"AllPosts201811_202003 minus 'No Text', N={len(train)+len(test)}",
                    "split": name, "system": f"{key} {kind} LR C={best['C']} max_features={best['max_features']} clean={do_clean}",
                    "result": f"test F1={res['models'][key]['f1']:.3f} PR-AUC={res['models'][key]['pr_auc']:.3f}"})
    res["ci_politician"] = boot(test, yte, preds, cuts, "politician")
    res["ci_post"] = boot(test, yte, preds, cuts, "post")
    res["seconds"] = round(time.time() - t0, 1)
    return res, yte, preds, cuts, fitted

def main():
    df, funnel = load()
    # main split: random 80/20 per politician, identical texts kept together, seed 0, frozen
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    tr_idx, te_idx = next(sgk.split(df, df["page"], df["textgroup"]))
    train, test = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
    assert not set(train.textgroup) & set(test.textgroup)
    test[["Post_ID"]].to_csv(OUT / "frozen_test_ids.csv", index=False)
    funnel["split_main"] = {"train": len(train), "test": len(test), "pages_in_test": int(test.page.nunique()),
                            "test_share_min_page": float((test.page.value_counts() / df.page.value_counts()).min()),
                            "test_share_max_page": float((test.page.value_counts() / df.page.value_counts()).max())}
    allres = {"funnel": funnel}
    r, yte, preds, cuts, fitted = run("random_80_20", train, test)
    allres["main"] = r
    # predictions for error analysis
    pr = test[["Post_ID", "page", "date", "text", "comments"]].copy()
    pr["viral"] = yte
    for k in preds: pr[f"p_{k}"] = preds[k]; pr[f"pred_{k}"] = (preds[k] >= cuts[k]).astype(int)
    pr["threshold_comments"] = pr["page"].map(thresholds(train))
    pr.to_csv(OUT / "test_predictions_main.csv", index=False)
    # discriminative words from the combined model (text part)
    f, m = fitted["m3"]; vocab = f.tf.get_feature_names_out(); coef = m.coef_[0][-len(vocab):]
    o = np.argsort(coef)
    allres["top_words"] = {"viral": [(vocab[i], float(coef[i])) for i in o[::-1][:20]],
                           "non_viral": [(vocab[i], float(coef[i])) for i in o[:20]]}
    # robustness 1: forward time split
    tr2, te2 = df[df.date < "2020-01-01"].copy(), df[df.date >= "2020-01-01"].copy()
    te2 = te2[te2.page.isin(tr2.page.unique())]
    allres["time_split"] = run("time_forward", tr2, te2)[0]
    # robustness 2: text cleaning off (models 2 and 3)
    allres["no_cleaning"] = run("random_80_20_noclean", train, test, do_clean=False, kinds=("text", "comb"))[0]
    allres["env"] = {"python": platform.python_version(), "sklearn": sklearn.__version__, "pandas": pd.__version__,
                     "numpy": np.__version__, "seed": SEED, "n_boot": N_BOOT, "quick": QUICK,
                     "cpu": platform.processor() or platform.machine(), "date": dt.datetime.now().isoformat(timespec="minutes")}
    (OUT / ("results_quick.json" if QUICK else "results.json")).write_text(json.dumps(allres, ensure_ascii=False, indent=1, default=float))
    pd.DataFrame(LOG).to_csv(OUT / "experiment_log.csv", mode="a", index=False, header=not (OUT / "experiment_log.csv").exists())
    subprocess.run(f"{sys.executable} -m pip freeze > {OUT/'requirements.lock'}", shell=True)
    print(json.dumps({k: allres[k] for k in ("funnel",)}, ensure_ascii=False, indent=1))
    for k in ("main", "time_split", "no_cleaning"):
        R = allres[k]; print("\n##", k, {x: R[x] for x in ("n_train", "n_test", "pages_test", "viral_train", "viral_test", "prevalence_test", "seconds")})
        for mk, mv in R["models"].items():
            print(f"  {mk}: F1={mv['f1']:.3f} P={mv['precision']:.3f} R={mv['recall']:.3f} PR-AUC={mv['pr_auc']:.3f} TP={mv['tp']} FP={mv['fp']} FN={mv['fn']}",
                  ("| C=%s maxf=%s cut=%.3f cvF1=%.3f folds=%s" % (mv['tuning']['C'], mv['tuning']['max_features'], mv['tuning']['decision_threshold'], mv['tuning']['cv_f1_at_threshold'], [round(x, 3) for x in mv['tuning']['fold_f1_at_threshold']])) if 'tuning' in mv else "")
        print("  CI politician:", json.dumps(R["ci_politician"]))
        print("  CI post:", json.dumps(R["ci_post"]))
    print("\nTOP viral:", [w for w, _ in allres["top_words"]["viral"]])
    print("TOP non-viral:", [w for w, _ in allres["top_words"]["non_viral"]])

if __name__ == "__main__":
    main()
