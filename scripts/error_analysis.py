"""Automatic error analysis (sec. 5): rule-based categories over ALL errors of the combined model (main split).

Usage: .venv/bin/python scripts/error_analysis.py
Reads results/test_predictions_main.csv; writes results/error_analysis.json and results/errors_main.csv.
Each category is reported for false positives, false negatives AND correct predictions, because a category
explains errors only if it is more frequent among errors than among correct predictions.
"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
pr = pd.read_csv(R / "test_predictions_main.csv", dtype={"Post_ID": "string"}, parse_dates=["date"])
pred, y = pr["pred_m3"], pr["viral"]
pr["outcome"] = np.select([(pred == 1) & (y == 0), (pred == 0) & (y == 1), (pred == 1) & (y == 1)], ["FP", "FN", "TP"], "TN")

# full dataset with training-based labels, for the event-day rule
raw = pd.read_csv(ROOT / "data/raw/AllPosts201811_202003.csv", dtype={"Post_ID": "string"})
raw = raw[raw["Data"].fillna("").str.strip() != "No Text"].copy()
raw["comments"] = pd.to_numeric(raw["Number_of_comments"].astype(str).str.replace(",", ""))
raw["day"] = pd.to_datetime(raw["Date"], format="%b %d, %Y @ %H:%M:%S.%f").dt.date
raw = raw[raw["day"] < pd.Timestamp("2020-03-03").date()].copy()  # same period cut as run_experiments.py
thr = pr.drop_duplicates("page").set_index("page")["threshold_comments"]
raw["viral"] = raw["comments"] > raw["PageName"].map(thr)
viral_per_day = raw.groupby("day")["viral"].sum()

test_ids = set(pr["Post_ID"])
train_words = raw[~raw["Post_ID"].isin(test_ids)]["Data"].str.split().str.len()
SHORT = int(train_words.quantile(0.25))  # short = bottom quarter of training posts by word count

QUOTE = re.compile(r'["“”״]\s*[^"“”״]*\s[^"“”״]*["“”״]')  # a pair of quote marks enclosing 2+ words (not acronyms like צה"ל)
def has_quote(t):
    return any(len(m.group(0).split()) >= 2 for m in QUOTE.finditer(t))
words = pr["text"].str.split().str.len()
cats = {
    "short": words <= SHORT,
    "quote": pr["text"].map(has_quote),
    "mixed_language": pr["text"].str.contains(r"[A-Za-z]{3,}|[\u0600-\u06FF]", regex=True),
    "link": pr["text"].str.contains(r"https?://|www\.", regex=True),
    "event_day": pr["date"].dt.date.map(viral_per_day).fillna(0) >= 3,
    "near_threshold": (pr["comments"] - pr["threshold_comments"]).abs() <= 0.10 * pr["threshold_comments"],
}
for k, v in cats.items(): pr[k] = v.astype(bool)
pr["no_category"] = ~pr[list(cats)].any(axis=1)

out = {"rules": {"short": f"<= {SHORT} words (bottom 25% of training posts)", "quote": "pair of quote marks around 2+ words",
                 "mixed_language": "a Latin word of 3+ letters or any Arabic letter", "link": "contains a URL",
                 "event_day": "posted on a day with >= 3 viral posts across all politicians",
                 "near_threshold": "comment count within ±10% of the politician's viral threshold"},
       "counts": pr["outcome"].value_counts().to_dict(), "share_pct": {}}
for g in ["FP", "FN", "TP", "TN"]:
    sub = pr[pr.outcome == g]
    out["share_pct"][g] = {k: round(100 * sub[k].mean(), 1) for k in list(cats) + ["no_category"]}
# errors by politician
err = pr[pr.outcome.isin(["FP", "FN"])]
out["errors_by_politician"] = err.groupby(["page", "outcome"]).size().unstack(fill_value=0).to_dict(orient="index")
err[["Post_ID", "page", "date", "outcome", "comments", "threshold_comments", "p_m3", "text"] + list(cats) + ["no_category"]].to_csv(R / "errors_main.csv", index=False)
(R / "error_analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
print(json.dumps({k: out[k] for k in ("rules", "counts", "share_pct")}, ensure_ascii=False, indent=1))
