"""Extraction cost from BILLED token counts of stored o3 runs (2026-12-31).

experiment_review_extraction_cost.py gives a range (USD 32 to 118 per 1,000 documents)
because the reasoning tokens of the original run were not stored. Two later runs with the
released prompt, the same model (o3, effort medium) and the same request shape did store
the usage record of every response:
  phase2_results/multimodel_raw/A_o3/          20 chain-yielding documents (repeat run)
  phase2_results/baselines_raw/U_unconditioned/ 20 documents drawn from the whole corpus
This script reads the billed input, output and reasoning tokens of those responses, relates
the billed output to the number of nodes and edges each response returned, and scales that
to the corpus with the exact input tokens and element counts of the cost receipt.

What it does NOT do: it does not read an invoice, it does not include failed or repeated
requests, and its prices are assumptions (o3 batch: USD 1 per million input tokens, USD 4
per million output tokens, reasoning billed as output).

Output: phase2_results/experiment_review_measured_cost_report.json
"""

import json
import statistics
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).parent
RES = ROOT / "phase2_results"
ARMS = {
    "A_o3 (20 chain-yielding documents, repeat run)": RES / "multimodel_raw/A_o3",
    "U_unconditioned (20 documents from the whole corpus)": RES
    / "baselines_raw/U_unconditioned",
}
COST = RES / "experiment_review_extraction_cost_report.json"
OUT = RES / "experiment_review_measured_cost_report.json"
# o3 batch rate at the time of the run: USD 2 / 8 per million tokens standard, half in
# batch. o3 is no longer on OpenAI's pricing page (read 2026-12-31); the rate is the one
# recorded in the project notes of September 2025 and in third-party price pages.
USD_IN, USD_OUT = 1.00, 4.00
JUDGE = RES / "experiment_review_judge_chainyielding_report.json"
JUDGE_IN, JUDGE_OUT = 1.50, 7.50  # claude-sonnet-4-5, batch
PRICES_READ = (
    "2026-12-31: https://platform.openai.com/docs/pricing (batch tier table) and "
    "https://platform.claude.com/docs/en/about-claude/pricing (table 'Batch processing')"
)
# model: (batch input, batch output, source), USD per million tokens
OTHER_MODELS_BATCH = {
    "GPT-6.2 Sol": (1.00, 5.00, "OpenAI pricing page, batch tier"),
    "Claude Opus 5.5": (2.00, 10.00, "Anthropic pricing page, batch processing"),
    "Claude Fable 5.2": (4.00, 20.00, "Anthropic pricing page, batch processing"),
    "GPT-6.1 Terra (smaller model class)": (
        0.50,
        2.50,
        "OpenAI pricing page, batch tier",
    ),
}


def find_usage(obj):
    """Return the first dict that holds input and output token counts."""
    if isinstance(obj, dict):
        keys = set(obj)
        if {"input_tokens", "output_tokens"} <= keys:
            return obj
        for v in obj.values():
            u = find_usage(v)
            if u:
                return u
    elif isinstance(obj, list):
        for v in obj:
            u = find_usage(v)
            if u:
                return u
    return None


def count_elements(text):
    """Nodes plus edges of the JSON block in a response text; None if it does not parse."""
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        d = json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(d, dict) and "nodes" in d:
                        return len(d.get("nodes", [])) + len(d.get("edges", []))
                    break
        start = text.find("{", start + 1)
    return None


def main():
    for p in list(ARMS.values()) + [COST]:
        if not p.exists():
            raise SystemExit(
                f"FATAL: input not found\n  expected artifact: {p}\n  produced by: "
                "experiment_review_multimodel_consistency.py, experiment_review_baselines.py, "
                "experiment_review_extraction_cost.py\n  this script does NOT estimate around "
                "a missing input."
            )
    rows = []
    per_arm = {}
    for arm, folder in ARMS.items():
        n_files = n_used = 0
        for fp in sorted(folder.glob("*.json")):
            n_files += 1
            d = json.loads(fp.read_text(encoding="utf-8"))
            if d.get("model") != "o3":
                continue
            u = find_usage(d)
            if not u:
                continue
            reasoning = u.get("reasoning_tokens")
            if reasoning is None:
                reasoning = (u.get("output_tokens_details") or {}).get(
                    "reasoning_tokens"
                )
            if reasoning is None:
                continue
            elements = count_elements(d.get("text") or "")
            rows.append(
                {
                    "arm": arm,
                    "file": fp.name,
                    "input": u["input_tokens"],
                    "output_billed": u["output_tokens"],
                    "reasoning": reasoning,
                    "visible": u["output_tokens"] - reasoning,
                    "elements": elements,
                }
            )
            n_used += 1
        per_arm[arm] = {"files": n_files, "with_usage_record": n_used}
        print(arm, per_arm[arm], flush=True)
    if not rows:
        raise SystemExit("FATAL: no o3 response with a usage record was found.")

    def cost(r):
        return (r["input"] * USD_IN + r["output_billed"] * USD_OUT) / 1e6

    def summarize(rs):
        with_el = [r for r in rs if r["elements"]]
        return {
            "n": len(rs),
            "mean_input_tokens": round(statistics.fmean(r["input"] for r in rs)),
            "mean_billed_output_tokens": round(
                statistics.fmean(r["output_billed"] for r in rs)
            ),
            "mean_reasoning_tokens": round(
                statistics.fmean(r["reasoning"] for r in rs)
            ),
            "reasoning_tokens_per_visible_output_token": round(
                sum(r["reasoning"] for r in rs) / sum(r["visible"] for r in rs), 2
            ),
            "usd_per_1000_documents": round(
                1000 * statistics.fmean(cost(r) for r in rs), 1
            ),
            "n_with_parsed_graph": len(with_el),
            "billed_output_tokens_per_element": round(
                sum(r["output_billed"] for r in with_el)
                / sum(r["elements"] for r in with_el),
                1,
            )
            if with_el
            else None,
        }

    by_arm = {
        arm: summarize([r for r in rows if r["arm"] == arm])
        for arm in ARMS
        if any(r["arm"] == arm for r in rows)
    }
    pooled = summarize(rows)

    c = json.loads(COST.read_text(encoding="utf-8"))
    n_docs = c["coverage"]["corpus_documents_in_graph"]
    corpus_in = c["input_tokens_per_document_EXACT"]["total"]
    el_per_doc = (
        c["elements_per_document"]["mean_nodes"]
        + c["elements_per_document"]["mean_edges"]
    )
    projections = {}
    for name, s in list(by_arm.items()) + [("pooled", pooled)]:
        if not s["billed_output_tokens_per_element"]:
            continue
        out_tokens = s["billed_output_tokens_per_element"] * el_per_doc * n_docs
        usd = (corpus_in * USD_IN + out_tokens * USD_OUT) / 1e6
        projections[name] = {
            "corpus_billed_output_tokens_projected": round(out_tokens),
            "corpus_usd": round(usd),
            "usd_per_1000_documents": round(1000 * usd / n_docs, 1),
        }

    # ---- the same token volume at current batch prices of other reasoning models ------
    pooled_out = projections["pooled"]["corpus_billed_output_tokens_projected"]
    repriced = {}
    for model, (p_in, p_out, src) in OTHER_MODELS_BATCH.items():
        usd = (corpus_in * p_in + pooled_out * p_out) / 1e6
        repriced[model] = {
            "usd_per_million_input_batch": p_in,
            "usd_per_million_output_batch": p_out,
            "source": src,
            "corpus_usd": round(usd),
            "usd_per_1000_documents": round(1000 * usd / n_docs, 1),
        }

    # ---- the judge step, from the billed usage of the second judge run -----------------
    jr = json.loads(JUDGE.read_text(encoding="utf-8"))
    j_in, j_out = jr["usage"]["input_tokens"], jr["usage"]["output_tokens"]
    j_docs = 100
    j_usd = (j_in * JUDGE_IN + j_out * JUDGE_OUT) / 1e6
    judge = {
        "model": jr["model"],
        "documents_submitted": j_docs,
        "sample": "documents that yield a chain; these are longer than the average corpus "
        "document, so the figure is an upper value for the corpus average",
        "billed_input_tokens": j_in,
        "billed_output_tokens": j_out,
        "usd_per_million_input_batch": JUDGE_IN,
        "usd_per_million_output_batch": JUDGE_OUT,
        "usd_for_the_run": round(j_usd, 2),
        "usd_per_1000_documents": round(1000 * j_usd / j_docs, 1),
        "extraction_plus_judge_usd_per_1000_documents": round(
            projections["pooled"]["usd_per_1000_documents"] + 1000 * j_usd / j_docs
        ),
    }

    report = {
        "repriced_at_current_batch_prices": {
            "NOTE": "The token counts are those of o3. Another model tokenizes and reasons "
            "differently, so these rows reprice the o3 token volume; they are not a "
            "prediction of that model's own token count.",
            "prices_read": PRICES_READ,
            "models": repriced,
        },
        "judge_step": judge,
        "study": "extraction cost from billed token counts of stored o3 responses",
        "prices_ASSUMED": {
            "usd_per_million_input": USD_IN,
            "usd_per_million_output": USD_OUT,
            "note": "o3 batch rate; reasoning tokens are billed as output",
        },
        "files": per_arm,
        "sample_by_arm": by_arm,
        "sample_pooled": pooled,
        "corpus": {
            "documents": n_docs,
            "input_tokens_exact": corpus_in,
            "elements_per_document": round(el_per_doc, 2),
        },
        "corpus_projection": projections,
        "LIMIT": "40 documents at most; the corpus figure scales billed output tokens per "
        "returned node or edge to the corpus and uses the exact input tokens. "
        "Failed and repeated requests are not included. Not an invoice.",
        "rows": rows,
    }
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
