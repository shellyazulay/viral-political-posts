#!/usr/bin/env python3
"""Dataset sanity check (lecturer L03 slide 11 / L01 slides 27, 41). Read-only on data/raw.
Usage: python audit_data.py > refs/data_audit.json"""
import json, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
raw = ROOT / "data/raw/AllPosts201811_202003.csv"
posts = pd.read_csv(raw, dtype={"Post_ID": "string"})
R = {"file": str(raw.relative_to(ROOT)), "rows": len(posts), "columns": posts.columns.tolist()}
R["nulls"] = {c: int(v) for c, v in posts.isna().sum().items() if v}
R["post_id_unique"] = int(posts["Post_ID"].nunique())
R["post_id_duplicated_rows"] = int(posts["Post_ID"].duplicated().sum())
txt = posts["Data"].fillna("").astype(str)
R["empty_text"] = int((txt.str.strip() == "").sum())
R["top_texts"] = {k: int(v) for k, v in txt.str.strip().value_counts().head(5).items()}  # catches placeholders like "No Text"
R["no_text_placeholder"] = int(txt.str.strip().str.lower().eq("no text").sum())
txt = txt.where(~txt.str.strip().str.lower().eq("no text"), "")
norm = txt.str.strip().str.replace(r"\s+", " ", regex=True)
nz = norm[norm != ""]
R["dup_text_rows_extra"] = int(nz.duplicated().sum())
R["dup_text_groups"] = int(nz[nz.duplicated(keep=False)].nunique())
R["dup_text_cross_page_groups"] = int(posts.loc[nz.index].assign(t=nz).groupby("t")["PageName"].nunique().gt(1).sum())
# dates
d = pd.to_datetime(posts["Date"], format="%b %d, %Y @ %H:%M:%S.%f", errors="coerce")
R["date_parse_fail"] = int(d.isna().sum())
R["date_min"], R["date_max"] = str(d.min()), str(d.max())
# counts
def num(c):
    s = posts[c].astype(str).str.replace(",", "", regex=False).str.strip()
    v = pd.to_numeric(s, errors="coerce")
    return v, int(posts[c].astype(str).str.contains(",").sum()), int(v.isna().sum())
com, com_commas, com_bad = num("Number_of_comments")
R["comments"] = {"with_commas": com_commas, "unparsable": com_bad, "min": float(com.min()), "median": float(com.median()),
                 "mean": round(float(com.mean()), 1), "p95": float(com.quantile(.95)), "max": float(com.max()), "zero": int((com == 0).sum())}
# pages
pc = posts["PageName"].value_counts()
R["pages"] = int(pc.size)
R["posts_per_page"] = {k: int(v) for k, v in pc.items()}
# per-page top-5% (descriptive only; real threshold will be fit on training data)
tmp = pd.DataFrame({"page": posts["PageName"], "c": com, "d": d})
thr = tmp.groupby("page")["c"].transform(lambda s: s.quantile(0.95))
lab = tmp["c"] > thr
R["viral_if_full_data_gt_p95"] = int(lab.sum())
R["viral_if_full_data_ge_p95"] = int((tmp["c"] >= thr).sum())
# monthly volume
R["posts_per_month"] = {str(k): int(v) for k, v in tmp.groupby(tmp["d"].dt.to_period("M")).size().items()}
# text length
w = txt.str.split().str.len()
R["words"] = {"median": float(w.median()), "p05": float(w.quantile(.05)), "p95": float(w.quantile(.95)), "max": int(w.max())}
he = txt.str.contains(r"[\u0590-\u05FF]"); ar = txt.str.contains(r"[\u0600-\u06FF]"); en_only = txt.str.contains(r"[A-Za-z]") & ~he & ~ar
R["script"] = {"has_hebrew": int(he.sum()), "has_arabic": int(ar.sum()), "latin_only": int(en_only.sum())}
R["has_url"] = int(txt.str.contains(r"https?://|www\.").sum())
print(json.dumps(R, ensure_ascii=False, indent=1))
