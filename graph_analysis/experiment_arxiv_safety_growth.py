"""Growth of AI-safety-related arXiv submissions over the last 24 complete months.

What this script does
  1. Positives: the arXiv documents of this paper's corpus (new-style arXiv ids among the
     11,779 source URLs in phase2_results/node_attrs_slim.pkl). Title and abstract come
     from the arXiv API.
  2. Negatives: arXiv submissions listed in the six categories below, sampled from the same
     calendar years as the positives, excluding the positives.
  3. Classifier: TF-IDF (1-2 grams) + logistic regression on title + abstract. Five-fold
     out-of-fold predictions give the true-positive and false-positive rate at the chosen
     threshold.
  4. Scoring: each of the 24 months is cut into four date windows (days 1-8, 9-15, 16-23,
     24-end). The API gives the count of submissions in the six categories per window, and
     the sample is the first 500 submissions of each window (up to 2,000 per month).
     The share classified positive is corrected for the classifier's error rates
     (adjusted classify-and-count) and multiplied by the month's total.
  5. Fit: weighted least squares of log(count) on month index; doubling time with a
     parametric bootstrap interval.

What it does NOT do: it does not read full texts, it does not use an LLM, and it does not
measure the classifier's error rates on 2025-2026 papers (they are measured on the training
period). The receipt states that limit.

Run:  python -u graph_analysis/experiment_arxiv_safety_growth.py
Output: graph_analysis/phase2_results/experiment_arxiv_safety_growth_report.json
Cache:  graph_analysis/phase2_results/arxiv_growth_cache/ (API responses, safe to delete)
"""

import calendar
import json
import math
import os
import pickle
import random
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
PKL = os.path.join(HERE, "phase2_results", "node_attrs_slim.pkl")
OUT = os.path.join(HERE, "phase2_results", "experiment_arxiv_safety_growth_report.json")
CACHE = os.path.join(HERE, "phase2_results", "arxiv_growth_cache")
CATS = ["cs.AI", "cs.LG", "cs.CL", "cs.CY", "cs.CR", "stat.ML"]
CAT_Q = "(" + " OR ".join("cat:" + c for c in CATS) + ")"
MONTHS = (
    [(2024, 12)] + [(2025, m) for m in range(1, 13)] + [(2026, m) for m in range(1, 12)]
)
NEG_PER_POS = 3
PAGE = 500
PAGES_PER_MONTH = 4
SEED = 42
API = "http://export.arxiv.org/api/query?"
NS = {
    "a": "http://www.w3.org/2005/Atom",
    "o": "http://a9.com/-/spec/opensearch/1.1/",
    "x": "http://arxiv.org/schemas/atom",
}
T0 = time.time()
LAST_CALL = [0.0]

if not os.path.exists(PKL):
    sys.exit(
        "MISSING %s\nIt is produced by graph_analysis/phase2_step1_loadandparse.py from the "
        "released FalkorDB dump. This script does not rebuild it." % PKL
    )
os.makedirs(CACHE, exist_ok=True)


def log(msg):
    print("[%6.0fs] %s" % (time.time() - T0, msg), flush=True)


def api(params, key):
    """One API call, cached on disk, at most one request every 5 seconds, 10 attempts."""
    path = os.path.join(CACHE, key + ".xml")
    if os.path.exists(path) and os.path.getsize(path) > 200:
        return open(path, "rb").read()
    url = API + urllib.parse.urlencode(params)
    for attempt in range(1, 11):
        wait = 5.0 - (time.time() - LAST_CALL[0])
        if wait > 0:
            time.sleep(wait)
        LAST_CALL[0] = time.time()
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "research-script/1.0"}
            )
            raw = urllib.request.urlopen(req, timeout=180).read()
            root = ET.fromstring(raw)
            n_entries = len(root.findall("a:entry", NS))
            want = int(params.get("max_results", 1))
            total = root.find("o:totalResults", NS)
            total = int(total.text) if total is not None else -1
            # an empty page where entries are expected is the API's known transient failure
            if (
                want > 0
                and n_entries == 0
                and total != 0
                and "id_list" not in params
                and int(params.get("start", 0)) < max(total, 1)
            ):
                raise RuntimeError("empty page (total=%d)" % total)
            open(path, "wb").write(raw)
            return raw
        except Exception as e:  # noqa: BLE001 - retried, then re-raised below
            log("   API attempt %d failed for %s: %s" % (attempt, key, e))
            # a 429 means the API wants a pause; wait in 30-second steps and say so
            pause = 60 * attempt
            for left in range(pause, 0, -30):
                log("   waiting %d s before retry %d of %s" % (left, attempt + 1, key))
                time.sleep(min(30, left))
    raise RuntimeError("arXiv API failed 10 times for %s" % key)


def parse(raw):
    root = ET.fromstring(raw)
    total = root.find("o:totalResults", NS)
    total = int(total.text) if total is not None else -1
    rows = []
    for e in root.findall("a:entry", NS):
        idn = e.find("a:id", NS)
        ttl = e.find("a:title", NS)
        summ = e.find("a:summary", NS)
        if idn is None or ttl is None or summ is None or not (summ.text or "").strip():
            continue
        aid = re.sub(r"v\d+$", "", idn.text.rsplit("/abs/", 1)[-1])
        pc = e.find("x:primary_category", NS)
        rows.append(
            {
                "id": aid,
                "title": " ".join((ttl.text or "").split()),
                "abstract": " ".join(summ.text.split()),
                "published": e.find("a:published", NS).text[:10],
                "primary": pc.get("term") if pc is not None else "",
            }
        )
    return total, rows


def month_range(y, m):
    last = calendar.monthrange(y, m)[1]
    return "submittedDate:[%04d%02d010000 TO %04d%02d%02d2359]" % (y, m, y, m, last)


# ---------------------------------------------------------------- 1. positives
log("loading node table")
nodes = pickle.load(open(PKL, "rb"))
urls = {v.get("url") for v in nodes.values() if v.get("url")}
rx = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})")
pos_ids = sorted({m.group(1) for u in urls for m in [rx.search(u)] if m})
log(
    "corpus documents %d, of which arXiv with a new-style id %d"
    % (len(urls), len(pos_ids))
)
pos = []
for i in range(0, len(pos_ids), 100):
    chunk = pos_ids[i : i + 100]
    raw = api({"id_list": ",".join(chunk), "max_results": len(chunk)}, "pos_%04d" % i)
    pos += parse(raw)[1]
    log("positives fetched %d / %d" % (len(pos), len(pos_ids)))
pos = list({r["id"]: r for r in pos}.values())
pos_set = set(pos_ids)
year_counts = {}
for r in pos:
    y = int(r["published"][:4])
    year_counts[y] = year_counts.get(y, 0) + 1
log(
    "positives with an abstract %d; by year %s"
    % (len(pos), sorted(year_counts.items()))
)

# ---------------------------------------------------------------- 2. negatives
rng = random.Random(SEED)
neg = {}
for y in sorted(year_counts):
    need = NEG_PER_POS * year_counts[y]
    got = 0
    tries = 0
    while got < need and tries < 40:
        tries += 1
        m = rng.randint(1, 12)
        q = CAT_Q + " AND " + month_range(y, m)
        tot = parse(
            api(
                {"search_query": q, "max_results": 1, "start": 0},
                "negtot_%d_%02d" % (y, m),
            )
        )[0]
        if tot <= 0:
            continue
        size = min(200, need - got + 20)
        start = rng.randint(0, max(0, min(tot, 25000) - size))
        raw = api(
            {
                "search_query": q,
                "max_results": size,
                "start": start,
                "sortBy": "submittedDate",
                "sortOrder": "ascending",
            },
            "neg_%d_%02d_%05d_%d" % (y, m, start, size),
        )
        for r in parse(raw)[1]:
            if r["id"] not in pos_set and r["id"] not in neg and got < need:
                neg[r["id"]] = r
                got += 1
    log("negatives year %d: %d of %d (running total %d)" % (y, got, need, len(neg)))
neg = list(neg.values())


# ---------------------------------------------------------------- 3. classifier
def text(r):
    return r["title"] + ". " + r["abstract"]


X_txt = [text(r) for r in pos] + [text(r) for r in neg]
y = np.array([1] * len(pos) + [0] * len(neg))


def make_vec():
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        sublinear_tf=True,
        max_features=200000,
        stop_words="english",
    )


oof = np.zeros(len(y))
for k, (tr, te) in enumerate(
    StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_txt, y)
):
    v = make_vec()
    Xtr = v.fit_transform([X_txt[i] for i in tr])
    clf = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced")
    clf.fit(Xtr, y[tr])
    oof[te] = clf.predict_proba(v.transform([X_txt[i] for i in te]))[:, 1]
    log("fold %d done" % (k + 1))
# threshold: the lowest one whose out-of-fold false-positive rate is at most 2%
cands = sorted(set(np.round(oof, 3)))
thr = None
for t in cands:
    fpr = float(((oof >= t) & (y == 0)).sum()) / max(1, int((y == 0).sum()))
    if fpr <= 0.02:
        thr = float(t)
        break
if thr is None:
    sys.exit("no threshold reaches a 2% false-positive rate; classifier is not usable")
tp = int(((oof >= thr) & (y == 1)).sum())
fp = int(((oof >= thr) & (y == 0)).sum())
tpr = tp / float((y == 1).sum())
fpr = fp / float((y == 0).sum())
log(
    "threshold %.3f: true-positive rate %.3f, false-positive rate %.4f (out of fold)"
    % (thr, tpr, fpr)
)
vec = make_vec()
clf = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced")
clf.fit(vec.fit_transform(X_txt), y)
names = np.array(vec.get_feature_names_out())
top_terms = names[np.argsort(clf.coef_[0])[-40:]][::-1].tolist()

# ---------------------------------------------------------------- 4. monthly scoring
rows = []
examples = []
for yy, mm in MONTHS:
    # The API returns HTTP 500 for result offsets above about 10,000, so a month is never
    # paged deeply: it is cut into four date windows, each window reports its own total,
    # and the sample is the first PAGE submissions of each window.
    last_day = calendar.monthrange(yy, mm)[1]
    cuts = [1, 9, 16, 24, last_day + 1]
    total = 0
    sample = {}
    for w in range(PAGES_PER_MONTH):
        d0, d1 = cuts[w], cuts[w + 1] - 1
        q = CAT_Q + " AND submittedDate:[%04d%02d%02d0000 TO %04d%02d%02d2359]" % (
            yy,
            mm,
            d0,
            yy,
            mm,
            d1,
        )
        raw = api(
            {
                "search_query": q,
                "max_results": PAGE,
                "start": 0,
                "sortBy": "submittedDate",
                "sortOrder": "ascending",
            },
            "win_%d_%02d_%02d_%02d" % (yy, mm, d0, d1),
        )
        wtot, wrows = parse(raw)
        if wtot <= 0:
            sys.exit(
                "window %d-%02d-%02d..%02d returned total %d; stop, do not fit on a gap"
                % (yy, mm, d0, d1, wtot)
            )
        total += wtot
        for r in wrows:
            sample[r["id"]] = r
    sample = list(sample.values())
    if len(sample) < 500:
        sys.exit("month %d-%02d sample has only %d papers" % (yy, mm, len(sample)))
    pr = clf.predict_proba(vec.transform([text(r) for r in sample]))[:, 1]
    k = int((pr >= thr).sum())
    n = len(sample)
    raw_share = k / n
    adj_share = min(1.0, max(0.0, (raw_share - fpr) / (tpr - fpr)))
    order = np.argsort(-pr)
    for j in order[:3]:
        examples.append(
            {
                "month": "%d-%02d" % (yy, mm),
                "id": sample[j]["id"],
                "title": sample[j]["title"],
                "p": round(float(pr[j]), 3),
            }
        )
    # ten papers just above the threshold, for reading the boundary
    above = [j for j in np.argsort(pr) if pr[j] >= thr][:2]
    for j in above:
        examples.append(
            {
                "month": "%d-%02d" % (yy, mm),
                "id": sample[j]["id"],
                "title": sample[j]["title"],
                "p": round(float(pr[j]), 3),
                "boundary": True,
            }
        )
    rows.append(
        {
            "month": "%d-%02d" % (yy, mm),
            "total_in_six_categories": total,
            "sample_n": n,
            "sample_positive": k,
            "raw_share_pct": round(100 * raw_share, 2),
            "adjusted_share_pct": round(100 * adj_share, 2),
            "raw_count": round(raw_share * total, 1),
            "adjusted_count": round(adj_share * total, 1),
        }
    )
    log(
        "month %s: total %d, sample %d, positive %d (raw %.2f%%, adjusted %.2f%%) -> %.0f papers"
        % (
            rows[-1]["month"],
            total,
            n,
            k,
            100 * raw_share,
            100 * adj_share,
            adj_share * total,
        )
    )


# ---------------------------------------------------------------- 5. fit
def fit(counts, weights):
    t = np.arange(len(counts), dtype=float)
    ok = np.array(counts) > 0
    w = np.array(weights)[ok]
    A = np.vstack([t[ok], np.ones(ok.sum())]).T * np.sqrt(w)[:, None]
    b = np.log(np.array(counts)[ok]) * np.sqrt(w)
    slope, icpt = np.linalg.lstsq(A, b, rcond=None)[0]
    return float(slope), float(icpt)


def doubling(slope):
    return math.log(2) / slope if slope > 0 else float("inf")


def bootstrap(kind, B=4000):
    g = np.random.default_rng(SEED)
    out = []
    for _ in range(B):
        cs = []
        ws = []
        for r in rows:
            n = r["sample_n"]
            k = g.binomial(n, r["sample_positive"] / n)
            share = k / n
            if kind == "adjusted":
                share = max(0.0, (share - fpr) / (tpr - fpr))
            cs.append(share * r["total_in_six_categories"])
            ws.append(max(k, 1))
        s, _ = fit(cs, ws)
        out.append(s)
    return np.percentile(out, [2.5, 97.5]).tolist()


res = {}
for kind, key in (("adjusted", "adjusted_count"), ("raw", "raw_count")):
    counts = [r[key] for r in rows]
    weights = [max(r["sample_positive"], 1) for r in rows]
    s, i = fit(counts, weights)
    lo, hi = bootstrap(kind)
    res[kind] = {
        "slope_per_month": round(s, 5),
        "monthly_growth_pct": round(100 * (math.exp(s) - 1), 2),
        "doubling_time_months": round(doubling(s), 1),
        "doubling_time_months_95pct": [round(doubling(hi), 1), round(doubling(lo), 1)],
        "growth_over_24_months_factor": round(math.exp(s * 23), 2),
        "first_3_month_mean": round(float(np.mean(counts[:3])), 1),
        "last_3_month_mean": round(float(np.mean(counts[-3:])), 1),
    }
tot_s, _ = fit([r["total_in_six_categories"] for r in rows], [1.0] * len(rows))
res["all_submissions_in_six_categories"] = {
    "slope_per_month": round(tot_s, 5),
    "doubling_time_months": round(doubling(tot_s), 1),
    "first_month": rows[0]["total_in_six_categories"],
    "last_month": rows[-1]["total_in_six_categories"],
}

report = {
    "what": "Monthly count of arXiv submissions classified as AI-safety-related, "
    "2024-12 to 2026-11, and a log-linear growth fit.",
    "categories": CATS,
    "positives": {
        "n": len(pos),
        "source": "arXiv documents of the 11,779-document corpus",
        "by_year": year_counts,
    },
    "negatives": {
        "n": len(neg),
        "source": "arXiv submissions in the six categories, same "
        "calendar years, random month and offset, positives excluded",
    },
    "classifier": {
        "type": "TF-IDF 1-2 grams + logistic regression, title and abstract",
        "threshold": thr,
        "out_of_fold_true_positive_rate": round(tpr, 4),
        "out_of_fold_false_positive_rate": round(fpr, 4),
        "top_positive_terms": top_terms,
    },
    "monthly": rows,
    "fit": res,
    "examples_scored": examples,
    "limits": [
        "Error rates are measured on the training period (papers up to 2023), not on "
        "2025-2026 papers; vocabulary drift is not measured.",
        "Negatives are unlabeled arXiv papers, so a small share of them are safety papers; "
        "this raises the measured false-positive rate and lowers the adjusted count.",
        "Each month is a sample of up to 2,000 submissions, so monthly counts carry "
        "sampling error; the interval is a parametric bootstrap over that error only.",
        "The sample is the first 500 submissions of each of four date windows per month, "
        "not a random draw, because the API fails on deep result offsets.",
        "Monthly totals are the counts the arXiv API reports for the six categories; they "
        "were not checked against arXiv's own monthly statistics.",
        "The positive class is 'resembles the arXiv documents of this corpus', which is "
        "alignment and safety research as collected by the Alignment Research Dataset.",
    ],
    "seed": SEED,
}
json.dump(report, open(OUT, "w", encoding="utf-8"), indent=1)
log("WROTE %s" % OUT)
log("FIT adjusted: %s" % json.dumps(res["adjusted"]))
log("FIT raw:      %s" % json.dumps(res["raw"]))
log("FIT all:      %s" % json.dumps(res["all_submissions_in_six_categories"]))
