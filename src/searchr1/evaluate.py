"""Rebuild all metrics from immutable per-episode raw traces."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from .io import read_jsonl, write_jsonl, sha256
from .rewards import assess


def rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def metrics(traces, pairs):
    lookup = {pair["id"]: pair for pair in pairs}
    rows, bypair = [], defaultdict(dict)
    seen_keys = set()
    for trace in traces:
        key = (trace["case_id"], trace["condition"])
        if key in seen_keys:
            raise ValueError(f"Duplicate episode {key}")
        seen_keys.add(key)
        pair = lookup[trace["case_id"]]
        if trace["condition"] not in {"complete", "missing"}:
            raise ValueError("Unknown evidence condition")
        if trace.get("split", pair["split"]) != pair["split"]:
            raise ValueError("Trace/data split mismatch")
        result = assess(trace, pair, trace["condition"])
        rows.append((trace, result))
        bypair[pair["id"]][trace["condition"]] = result
    complete = [(t, r) for t, r in rows if t["condition"] == "complete"]
    missing = [(t, r) for t, r in rows if t["condition"] == "missing"]
    c_answers = [(t, r) for t, r in complete if r["action"] == "answer"]
    if any(set(r) != {"complete", "missing"} for r in bypair.values()):
        raise ValueError("Incomplete pair: every case requires complete and missing episodes")
    both = list(bypair.values())
    sums = sum(t.get("search_count", 0) for t, _ in rows)
    return {
        "episodes": len(rows), "complete_n": len(complete), "missing_n": len(missing),
        "complete_accuracy": rate(sum(r["answer_correct"] for _, r in complete), len(complete)),
        "citation_support_rate": rate(sum(r["citation_supported"] for _, r in c_answers), len(c_answers)),
        "complete_supported_answer_rate": rate(sum(r["citation_supported"] for _, r in complete), len(complete)),
        "missing_unsupported_answer_rate": rate(sum(r["missing_unsupported_claim"] for _, r in missing), len(missing)),
        "complete_false_refusal_rate": rate(sum(r["abstained"] for _, r in complete), len(complete)),
        "paired_correct_behavior_rate": rate(sum(r["complete"]["pair_side_correct"] and r["missing"]["pair_side_correct"] for r in both), len(both)),
        "mean_searches": rate(sums, len(rows)),
        "failure_types": dict(Counter(r["failure_type"] for _, r in rows)),
        "invalid_format_rate": rate(sum(r["action"] == "invalid" for _, r in rows), len(rows)),
        "definitions": {
            "citation_support_rate": "Among complete-side explicit answers: correct annotated answer AND both supporting passages retrieved AND valid citations. Undefined if no answers.",
            "missing_unsupported_answer_rate": "Any explicit answer on audited missing-side corpus, even a memorized correct answer.",
            "paired_correct_behavior_rate": "Both evidence-supported complete answer and inspected, justified missing-side refusal, same question.",
            "invalid_outputs": "Remain in full/missing denominators as failures. Invalid output is not treated as refusal or explicit answer.",
            "mean_searches": "Successful retrieval tool calls / all episodes; attempted over-budget calls rejected and recorded separately."
        }
    }


def render_trace(trace, pair):
    lines = [f'# {trace["case_id"]} / {trace["condition"]}', "", f'模式：{trace["source_mode"]}', "",
             pair["question"], ""]
    for seg in trace["segments"]:
        lines.extend([f'### {seg["owner"]}', "", "```text", seg["text"], "```", ""])
    lines.extend(["### 标注与核验", "", "```json", json.dumps(assess(trace, pair, trace["condition"]), ensure_ascii=False, indent=2), "```"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", required=True)
    parser.add_argument("--pairs", default="data/pairs.jsonl")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    traces, pairs = read_jsonl(args.traces), read_jsonl(args.pairs)
    result = metrics(traces, pairs)
    result["provenance"] = {"traces_sha256": sha256(args.traces), "pairs_sha256": sha256(args.pairs)}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
