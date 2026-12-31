"""Two measurements for the requirements table of the manuscript (2026-12-31).

CONDENSED. Tokens of a stored reasoning chain against tokens of its source document.
A chain is rendered the way a lookup returns it: one line per node in chain order,
"<stage>: <name>", plus the source URL. A second rendering adds the stored description of
each node. Document tokens are the ARD source text. Tokenizer o200k_base, the same as
experiment_review_extraction_cost.py.

NAVIGABLE. Do similarity edges lead from a risk node to a risk node of a RELATED document?
"Related" is taken from a grouping we did not make: the AI Safety Graph (Apart Research)
sorts 554 arXiv papers into 160 subcategories in 29 categories; 534 of them are in our
corpus. For every pair of those documents that is joined by at least one similarity edge
between two risk nodes at a cosine threshold, we count how often the two documents share a
subcategory (and a category), and compare with the same share over ALL pairs of those
documents (the rate expected if similarity edges were unrelated to topic).

What this script does NOT do: it calls no model, it does not test whether an agent can
use chains, and it does not judge whether two similar nodes mean the same thing.

Inputs (all local):
  phase1_rawpathsfiles/paths_hopwise_v4_edge_only_deduped.jsonl   (phase1_dedup_paths.py)
  phase2_results/step1_load_and_parse_umapwithoutlocalsatellites/graph_node_attributes.pkl
  phase2_results/step1_load_and_parse_umapwithoutlocalsatellites/graph_edge_data.pkl
  phase2_results/external_artifacts/categories.json    (experiment_review_artifact_comparison.py)
  phase2_results/experiment_review_artifact_comparison_report.json -> title_to_url
  ../intervention_graph_creation/data/raw/ard_json_full/*.jsonl
Output: phase2_results/experiment_review_condensed_navigable_report.json
"""

import itertools
import json
import pickle
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import tiktoken

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).parent
REPO = ROOT.parent
STEP1 = ROOT / "phase2_results/step1_load_and_parse_umapwithoutlocalsatellites"
NODES = STEP1 / "graph_node_attributes.pkl"
EDGES = STEP1 / "graph_edge_data.pkl"
PATHS = ROOT / "phase1_rawpathsfiles/paths_hopwise_v4_edge_only_deduped.jsonl"
ARD = REPO / "intervention_graph_creation/data/raw/ard_json_full"
CATEGORIES = ROOT / "phase2_results/external_artifacts/categories.json"
ARTIFACT = ROOT / "phase2_results/experiment_review_artifact_comparison_report.json"
OUT = ROOT / "phase2_results/experiment_review_condensed_navigable_report.json"

ENCODING = "o200k_base"
THRESHOLDS = [0.80, 0.85, 0.90, 0.95]
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def fail(msg, artifact, produced_by):
    raise SystemExit(
        f"FATAL: {msg}\n  expected artifact: {artifact}\n  produced by: {produced_by}\n"
        "  this script does NOT estimate around a missing input."
    )


def stats(xs):
    xs = sorted(xs)
    n = len(xs)
    return {
        "n": n,
        "mean": round(statistics.fmean(xs), 1),
        "median": round(statistics.median(xs), 1),
        "p10": round(xs[int(0.10 * (n - 1))], 1),
        "p90": round(xs[int(0.90 * (n - 1))], 1),
        "min": round(xs[0], 1),
        "max": round(xs[-1], 1),
        "total": round(sum(xs), 1),
    }


def stage_of(a):
    if a.get("type") == "intervention":
        return "intervention"
    return str(a.get("concept_category") or "concept").replace("_", " ")


def main():
    for path, how in [
        (NODES, "phase2_step1_loadandparse.py"),
        (EDGES, "phase2_step1_loadandparse.py"),
        (PATHS, "phase1_dedup_paths.py"),
        (ARD, "download_ard.py in that directory"),
        (
            CATEGORIES,
            "experiment_review_artifact_comparison.py (prints the curl command)",
        ),
        (ARTIFACT, "experiment_review_artifact_comparison.py"),
    ]:
        if not path.exists():
            fail("input not found", path, how)

    enc = tiktoken.get_encoding(ENCODING)

    log("loading node attributes (3.3 GB file, a few minutes)")
    raw_nodes = pickle.load(open(NODES, "rb"))
    nodes = {}
    for nid, a in raw_nodes.items():
        nodes[nid] = {
            "name": a.get("name") or "",
            "description": a.get("description") or "",
            "type": a.get("type"),
            "concept_category": a.get("concept_category"),
            "url": a.get("url"),
        }
    del raw_nodes
    log(f"nodes: {len(nodes)}")
    if len(nodes) != 200525:
        fail(
            f"expected 200,525 nodes, found {len(nodes)}",
            NODES,
            "phase2_step1_loadandparse.py",
        )

    chains = []
    with open(PATHS, encoding="utf-8") as fh:
        for line in fh:
            chains.append(json.loads(line)["path"])
    chain_urls = {nodes[p[0]]["url"] for p in chains}
    log(f"chains: {len(chains)} from {len(chain_urls)} documents")
    if len(chains) != 2772 or len(chain_urls) != 1868:
        fail(
            "chain set is not the released 2,772 chains from 1,868 documents",
            PATHS,
            "phase1_dedup_paths.py",
        )

    # ------------------------------------------------------------------ CONDENSED
    corpus_urls = {a["url"] for a in nodes.values() if a["url"]}
    doc_tokens = {}
    for fp in sorted(ARD.glob("*.jsonl")):
        with open(fp, encoding="utf-8") as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                u = d.get("url")
                if u not in corpus_urls or u in doc_tokens:
                    continue
                doc_tokens[u] = len(
                    enc.encode(d.get("text") or "", disallowed_special=())
                )
        log(f"  {fp.name}: {len(doc_tokens)} documents tokenized")
    if len(doc_tokens) != len(corpus_urls):
        fail(
            f"{len(corpus_urls) - len(doc_tokens)} corpus documents have no ARD text",
            ARD,
            "download_ard.py",
        )

    def render(path, with_description):
        lines = []
        for nid in path:
            a = nodes[nid]
            line = f"{stage_of(a)}: {a['name']}"
            if with_description and a["description"]:
                line += f" -- {a['description']}"
            lines.append(line)
        lines.append(f"source: {nodes[path[0]]['url']}")
        return "\n".join(lines)

    names_tok, desc_tok = [], []
    per_doc_names, per_doc_desc = defaultdict(int), defaultdict(int)
    for i, p in enumerate(chains):
        u = nodes[p[0]]["url"]
        tn = len(enc.encode(render(p, False), disallowed_special=()))
        td = len(enc.encode(render(p, True), disallowed_special=()))
        names_tok.append(tn)
        desc_tok.append(td)
        per_doc_names[u] += tn
        per_doc_desc[u] += td
    log("chains tokenized")

    ratio_names = [doc_tokens[u] / per_doc_names[u] for u in chain_urls]
    ratio_desc = [doc_tokens[u] / per_doc_desc[u] for u in chain_urls]
    chain_doc_tokens = [doc_tokens[u] for u in chain_urls]

    # whole graph: every node of every document, names only and with descriptions
    graph_names = graph_desc = 0
    for i, a in enumerate(nodes.values()):
        graph_names += len(
            enc.encode(f"{stage_of(a)}: {a['name']}", disallowed_special=())
        )
        graph_desc += len(
            enc.encode(
                f"{stage_of(a)}: {a['name']} -- {a['description']}",
                disallowed_special=(),
            )
        )
        if i % 50000 == 0:
            log(f"  graph nodes tokenized: {i}/{len(nodes)}")
    corpus_doc_total = sum(doc_tokens.values())

    condensed = {
        "tokenizer": ENCODING,
        "rendering": "one line per node in chain order, '<stage>: <name>' (optionally "
        "' -- <description>'), plus one line 'source: <url>'",
        "tokens_per_chain_names_only": stats(names_tok),
        "tokens_per_chain_names_and_descriptions": stats(desc_tok),
        "tokens_per_chain_yielding_document": stats(chain_doc_tokens),
        "document_tokens_divided_by_tokens_of_all_its_chains_names_only": stats(
            ratio_names
        ),
        "document_tokens_divided_by_tokens_of_all_its_chains_with_descriptions": stats(
            ratio_desc
        ),
        "chain_set_total_tokens_names_only": sum(names_tok),
        "chain_set_total_tokens_with_descriptions": sum(desc_tok),
        "chain_yielding_documents_total_tokens": sum(chain_doc_tokens),
        "chain_set_reduction_factor_names_only": round(
            sum(chain_doc_tokens) / sum(names_tok), 1
        ),
        "chain_set_reduction_factor_with_descriptions": round(
            sum(chain_doc_tokens) / sum(desc_tok), 1
        ),
        "full_graph_tokens_names_only": graph_names,
        "full_graph_tokens_with_descriptions": graph_desc,
        "corpus_documents_total_tokens": corpus_doc_total,
        "full_graph_reduction_factor_names_only": round(
            corpus_doc_total / graph_names, 1
        ),
        "full_graph_reduction_factor_with_descriptions": round(
            corpus_doc_total / graph_desc, 1
        ),
        "LIMIT": "Counts tokens only. It does not show that a model answers as well from a "
        "chain as from the document; the chain set holds 1.5 chains per document "
        "and is a selected subset of the arguments in it.",
    }
    log("condensed done")

    # ------------------------------------------------------------------ NAVIGABLE
    cats = json.loads(CATEGORIES.read_text(encoding="utf-8"))
    title_to_url = json.loads(ARTIFACT.read_text(encoding="utf-8"))["title_to_url"]
    norm = {" ".join(t.lower().split()): u for t, u in title_to_url.items()}
    url_sub, url_cat = defaultdict(set), defaultdict(set)
    for cat, subs in cats.items():
        for sub, titles in subs.items():
            for t in titles:
                u = title_to_url.get(t) or norm.get(" ".join(t.lower().split()))
                if u:
                    url_sub[u].add((cat, sub))
                    url_cat[u].add(cat)
    labeled = sorted(url_sub)
    log(f"labeled documents: {len(labeled)}")
    if len(labeled) != 534:
        fail(
            f"expected 534 labeled documents, found {len(labeled)}",
            ARTIFACT,
            "experiment_review_artifact_comparison.py",
        )
    labeled_set = set(labeled)

    all_pairs = same_sub_all = same_cat_all = 0
    for a, b in itertools.combinations(labeled, 2):
        all_pairs += 1
        same_sub_all += bool(url_sub[a] & url_sub[b])
        same_cat_all += bool(url_cat[a] & url_cat[b])
    base_sub = same_sub_all / all_pairs
    base_cat = same_cat_all / all_pairs

    is_risk = {nid for nid, a in nodes.items() if a["concept_category"] == "risk"}
    chain_risks = {p[0] for p in chains}
    log("loading edges")
    edges = pickle.load(open(EDGES, "rb"))
    pairs_at = {t: set() for t in THRESHOLDS}
    risk_cross_doc_neighbors = {t: defaultdict(int) for t in THRESHOLDS}
    n_sim_risk = 0
    all_sim_at = {t: 0 for t in THRESHOLDS}
    same_kind_sim_at = {t: 0 for t in THRESHOLDS}
    edges_to_unknown_nodes = 0
    chain_nodes = {n for p in chains for n in p}
    labeled_chain = sorted(labeled_set & chain_urls)
    cs_all = cs_sub = cs_cat = 0
    for a, b in itertools.combinations(labeled_chain, 2):
        cs_all += 1
        cs_sub += bool(url_sub[a] & url_sub[b])
        cs_cat += bool(url_cat[a] & url_cat[b])
    labeled_chain = set(labeled_chain)
    cs_pairs_any = {t: set() for t in THRESHOLDS}
    cs_pairs_risk = {t: set() for t in THRESHOLDS}
    for i, e in enumerate(edges):
        if i % 400000 == 0:
            log(f"  edges scanned: {i}/{len(edges)}")
        if e.get("type") != "SIMILARITY":
            continue
        # The stored score is a Euclidean distance between unit vectors (a stored 0.55
        # is a cosine similarity of 0.85), so cosine = 1 - d^2 / 2.
        dist = float(e["similarity_score"])
        score = 1.0 - dist * dist / 2.0
        s, t = e["source"], e["target"]
        if s not in nodes or t not in nodes:
            edges_to_unknown_nodes += 1
            continue
        same_kind = stage_of(nodes[s]) == stage_of(nodes[t])
        for thr in THRESHOLDS:
            if score >= thr:
                all_sim_at[thr] += 1
                if same_kind:
                    same_kind_sim_at[thr] += 1
        us, ut = nodes[s]["url"], nodes[t]["url"]
        # Subset after all selection rules: both nodes are in a chain of the chain set.
        if (
            same_kind
            and s in chain_nodes
            and t in chain_nodes
            and us
            and ut
            and us != ut
            and us in labeled_chain
            and ut in labeled_chain
        ):
            pair = (us, ut) if us < ut else (ut, us)
            for thr in THRESHOLDS:
                if score >= thr:
                    cs_pairs_any[thr].add(pair)
                    if s in chain_risks and t in chain_risks:
                        cs_pairs_risk[thr].add(pair)
        if s not in is_risk or t not in is_risk:
            continue
        if not us or not ut or us == ut:
            continue
        n_sim_risk += 1
        for thr in THRESHOLDS:
            if score >= thr:
                risk_cross_doc_neighbors[thr][s] += 1
                risk_cross_doc_neighbors[thr][t] += 1
                if us in labeled_set and ut in labeled_set:
                    pairs_at[thr].add((us, ut) if us < ut else (ut, us))
    del edges

    by_threshold = {}
    for thr in THRESHOLDS:
        prs = pairs_at[thr]
        n = len(prs)
        ss = sum(bool(url_sub[a] & url_sub[b]) for a, b in prs)
        sc = sum(bool(url_cat[a] & url_cat[b]) for a, b in prs)
        with_nb = sum(
            1 for r in chain_risks if risk_cross_doc_neighbors[thr].get(r, 0) > 0
        )
        all_with_nb = sum(
            1 for r in is_risk if risk_cross_doc_neighbors[thr].get(r, 0) > 0
        )
        by_threshold[f"{thr:.2f}"] = {
            "labeled_document_pairs_joined_by_a_risk_similarity_edge": n,
            "of_these_same_subcategory": ss,
            "share_same_subcategory_pct": round(100 * ss / n, 1) if n else None,
            "lift_over_all_pairs_subcategory": round((ss / n) / base_sub, 1)
            if n
            else None,
            "of_these_same_category": sc,
            "share_same_category_pct": round(100 * sc / n, 1) if n else None,
            "lift_over_all_pairs_category": round((sc / n) / base_cat, 1)
            if n
            else None,
            "chain_set_risk_nodes_with_a_similar_risk_in_another_document": with_nb,
            "chain_set_risk_nodes": len(chain_risks),
            "share_of_chain_set_risk_nodes_pct": round(
                100 * with_nb / len(chain_risks), 1
            ),
            "all_risk_nodes_with_a_similar_risk_in_another_document": all_with_nb,
            "share_of_all_risk_nodes_pct": round(100 * all_with_nb / len(is_risk), 1),
        }

    def subset_rows(pairs_by_thr):
        out = {}
        for thr in THRESHOLDS:
            prs = pairs_by_thr[thr]
            n = len(prs)
            ss = sum(bool(url_sub[a] & url_sub[b]) for a, b in prs)
            sc = sum(bool(url_cat[a] & url_cat[b]) for a, b in prs)
            out[f"{thr:.2f}"] = {
                "document_pairs_joined": n,
                "of_these_same_subcategory": ss,
                "share_same_subcategory_pct": round(100 * ss / n, 1) if n else None,
                "lift_subcategory": round((ss / n) / (cs_sub / cs_all), 1)
                if n
                else None,
                "of_these_same_category": sc,
                "share_same_category_pct": round(100 * sc / n, 1) if n else None,
            }
        return out

    chain_set_only = {
        "what": "The same test restricted to the chain set (after the two gates, the shape "
        "rules and the overlap filter): both nodes of a similarity edge lie in a "
        "chain of the 2,772-chain set, and both documents are labeled.",
        "labeled_documents_with_a_chain": len(labeled_chain),
        "all_pairs": cs_all,
        "all_pairs_same_subcategory_pct": round(100 * cs_sub / cs_all, 2),
        "all_pairs_same_category_pct": round(100 * cs_cat / cs_all, 2),
        "nodes_in_the_chain_set": len(chain_nodes),
        "joined_by_two_chain_start_risk_nodes": subset_rows(cs_pairs_risk),
        "joined_by_any_two_chain_nodes_of_the_same_kind": subset_rows(cs_pairs_any),
    }

    navigable = {
        "chain_set_only": chain_set_only,
        "independent_grouping": "AI Safety Graph (Apart Research): 554 arXiv papers in 160 "
        "subcategories and 29 categories, built from titles and "
        "abstracts; 534 papers are in our corpus",
        "labeled_documents": len(labeled),
        "all_pairs_of_labeled_documents": all_pairs,
        "all_pairs_same_subcategory": same_sub_all,
        "all_pairs_same_subcategory_pct": round(100 * base_sub, 2),
        "all_pairs_same_category": same_cat_all,
        "all_pairs_same_category_pct": round(100 * base_cat, 2),
        "risk_nodes": len(is_risk),
        "cross_document_risk_similarity_edges_in_file": n_sim_risk,
        "all_similarity_edges_by_threshold_CHECK": {
            f"{t:.2f}": all_sim_at[t] for t in THRESHOLDS
        },
        "same_kind_similarity_edges_by_threshold_CHECK": {
            f"{t:.2f}": same_kind_sim_at[t] for t in THRESHOLDS
        },
        "similarity_edges_with_an_end_outside_the_200525_nodes": edges_to_unknown_nodes,
        "CHECK_NOTE": "The manuscript (app:methods) gives 1,435,806 / 573,244 / 142,179 / "
        "9,111 similarity edges between nodes of the same kind at 0.80 / 0.85 / "
        "0.90 / 0.95. The same-kind counts above must reproduce these; if they "
        "do not, the score conversion is wrong.",
        "by_cosine_threshold": by_threshold,
        "LIMIT": "Tests risk nodes of 534 arXiv papers only (4.5% of the corpus). The "
        "grouping is by topic of the whole paper, so a shared subcategory shows "
        "that the two documents are on a related topic. It does not show that the "
        "two risk nodes state the same risk, and it does not test search by an "
        "agent.",
    }

    report = {
        "study": "tokens per chain against tokens per document; similarity edges against an "
        "independent topic grouping",
        "condensed": condensed,
        "navigable": navigable,
        "wall_clock_s": round(time.time() - T0, 1),
    }
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(f"written {OUT}")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
