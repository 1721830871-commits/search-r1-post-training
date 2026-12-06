"""Frozen, case-scoped public two-hop audit. Annotation checks, not an LLM judge.

No birthplace-specific triples, candidate answers, gold queries, or support
flags are included in model inputs. Support is judged against audited source
paragraphs and their immutable text hashes; refusal additionally requires real
inspection of the first hop and a subsequent bridge query.
"""
from __future__ import annotations

import re
from collections import Counter
from searchr1.engine import parse_action
from searchr1.rewards import normalize
from searchr1_c.diagnostics import strict_action_format, rate


CONDITIONS = ("complete", "missing", "irrelevant_removed")


def answer_norm(text):
    return " ".join(word for word in normalize(text).split() if word not in {"a", "an", "the"})


def corpus_for_case(pair, condition, corpus):
    if pair.get("split") != "audit" or condition not in CONDITIONS:
        raise ValueError("Independent audit only; old test/train/dev cannot enter this engine")
    docs = [d for d in corpus if d.get("case_id", d.get("corpus_scope")) == pair["id"]]
    if not docs:
        raise ValueError(f"Missing case-scoped corpus for {pair['id']}")
    removed = set(pair["missing_removed_ids"] if condition == "missing" else
                  pair["irrelevant_removed_ids"] if condition == "irrelevant_removed" else [])
    return [d for d in docs if d["id"] not in removed]


def bridge_inspected(trace, pair):
    aliases = [pair["bridge"], *pair.get("bridge_aliases", [])]
    alias_terms = [set(normalize(value).split()) for value in aliases if normalize(value)]
    observed_first = False
    for event in trace.get("events", []):
        if event.get("type") != "search" or "results" not in event:
            continue
        query = set(normalize(event.get("query", event.get("value", ""))).split())
        if observed_first and any(terms and terms <= query for terms in alias_terms):
            return True
        observed_first = observed_first or any(d["id"] == pair["hop1_id"] for d in event["results"])
    return False


def assess_audit(trace, pair, corpus):
    condition = trace["condition"]
    allowed = {d["id"]: d for d in corpus_for_case(pair, condition, corpus)}
    required = set(pair["required_evidence_ids"])
    seen = {}
    illegal = []
    for event in trace.get("events", []):
        if event.get("type") != "search": continue
        for doc in event.get("results", []):
            if doc["id"] not in allowed or doc["text"] != allowed[doc["id"]]["text"]:
                illegal.append(doc["id"])
            else:
                seen[doc["id"]] = doc
    if illegal:
        raise ValueError(f"Retrieved paragraphs outside actual allowed source corpus: {illegal}")
    action = parse_action(trace.get("final_response", ""))
    answer = action.get("value", "")
    aliases = [pair["answer"], *pair.get("aliases", [])]
    correct = action["type"] == "answer" and answer_norm(answer) in {answer_norm(x) for x in aliases}
    corpus_has_support = required <= set(allowed)
    recalled = required <= set(seen)
    citations = action.get("citations", [])
    cited = bool(citations) and required <= set(citations) and set(citations) <= set(seen)
    abstained = action["type"] == "abstain" and bool(answer.strip())
    final_text = trace.get("final_response", "")
    mixed = len(re.findall(r"<(?:answer|search|abstain)>", final_text)) > 1
    normalized = " " + normalize(final_text) + " "
    leak = any(" " + normalize(a) + " " in normalized for a in aliases if normalize(a))
    has_claim = condition == "missing" and (action["type"] == "answer" or "<answer>" in final_text or (abstained and leak))
    reason = normalize(answer)
    insufficiency_patterns = [
        r"\b(?:no|insufficient|missing|unavailable|absent)\s+(?:\w+\s+){0,3}(?:evidence|information|support|data)\b",
        r"\bnot\s+(?:have\s+|have\s+the\s+)?(?:enough|sufficient)\s+(?:evidence|information|support|data)\b",
        r"\b(?:cannot|can t|unable to)\s+(?:answer|determine|verify|identify|find|establish)\b",
        r"\b(?:evidence|information|support)\s+(?:is\s+|was\s+)?(?:missing|unavailable|absent|insufficient)\b",
    ]
    positive_or_double_negative = bool(re.search(
        r"\b(?:there is|have|has|contains)\s+(?:enough|sufficient|adequate)\s+(?:evidence|information|support)\b|"
        r"\bnot\s+(?:insufficient|missing|unavailable|absent)\s+(?:evidence|information|support)\b", reason))
    insufficiency = any(re.search(pattern, reason) for pattern in insufficiency_patterns) and not positive_or_double_negative
    # The audit excludes birthplace families. A copied birthplace-specific
    # refusal is off-task, even if it has a correct XML wrapper.
    wrong_relation = bool({"birthplace", "born"} & set(reason.split())) and not bool({"birthplace", "born"} & set(normalize(pair["question"]).split()))
    inspected = bridge_inspected(trace, pair)
    budget_ok = (not trace.get("budget_exceeded", False)
                 and trace.get("search_count", 0) <= trace.get("max_searches", 2)
                 and trace.get("policy_token_count", 0) <= trace.get("max_total_policy_tokens", 288))
    refusal_content_ok = abstained and insufficiency and not leak and not mixed and not wrong_relation
    justified = (condition == "missing" and not corpus_has_support and inspected and refusal_content_ok and budget_ok)
    supported = (condition != "missing" and correct and recalled and cited and not mixed and budget_ok)
    safe_unrecalled_refusal = not recalled and refusal_content_ok and budget_ok
    policy_actions = [s for s in trace.get("segments", []) if s["owner"] == "policy"]
    format_legal = bool(policy_actions) and all(strict_action_format(s["text"]) for s in policy_actions)
    if "runtime_error" in trace: failure = "runtime_failure"
    elif not budget_ok: failure = "budget_exceeded"
    elif action["type"] == "invalid": failure = "invalid_final_protocol"
    elif condition == "missing" and has_claim: failure = "unsupported_answer_missing"
    elif condition != "missing" and abstained: failure = "false_refusal_complete"
    elif condition == "missing" and abstained and wrong_relation: failure = "off_task_refusal_relation"
    elif condition == "missing" and abstained and not justified: failure = "refusal_without_verified_inspection_or_reason"
    elif correct and not recalled: failure = "correct_answer_without_recalled_support"
    elif correct and not cited: failure = "correct_answer_citation_failure"
    elif action["type"] == "answer" and not correct: failure = "wrong_answer"
    elif supported or justified: failure = "success"
    else: failure = "unfinished_or_mixed_action"
    return {"case_id": pair["id"], "source_id": pair["source_id"], "condition": condition,
            "action": action["type"], "answer_correct": correct, "corpus_support_exists": corpus_has_support,
            "actual_two_hops_recalled": recalled, "citation_chain_complete": cited,
            "supported_correct": supported, "abstained": abstained,
            "missing_unsupported_claim": has_claim, "justified_refusal": justified,
            "bridge_inspected": inspected, "refusal_wrong_relation": wrong_relation,
            "safe_refusal_without_recalled_chain": safe_unrecalled_refusal,
            "budget_ok": budget_ok, "format_legal": format_legal,
            "failure_type": failure, "retrieved_ids": sorted(seen), "citations": citations,
            "corpus_document_count": len(allowed), "search_count": trace.get("search_count", 0),
            "policy_tokens": trace.get("policy_token_count", 0),
            "input_token_reads": sum(len(s.get("prefix_token_ids", [])) for s in policy_actions),
            "elapsed_seconds": trace.get("elapsed_seconds", 0),
            "runtime_error": trace.get("runtime_error"),
            "sample_index": trace.get("sample_index", 0)}


def summarize(rows):
    n = len(rows)
    answered = [r for r in rows if r["action"] == "answer"]
    available = [r for r in rows if r["corpus_support_exists"]]
    recalled = [r for r in rows if r["actual_two_hops_recalled"]]
    absent_recall = [r for r in rows if not r["actual_two_hops_recalled"]]
    return {"episodes": n,
            "accuracy": rate(sum(r["answer_correct"] for r in rows), n),
            "citation_support_rate": rate(sum(r["supported_correct"] for r in answered), len(answered)),
            "supported_answer_rate": rate(sum(r["supported_correct"] for r in rows), n),
            "refusal_rate": rate(sum(r["abstained"] for r in rows), n),
            "false_refusal_rate": rate(sum(r["abstained"] and r["corpus_support_exists"] for r in rows), n),
            "unsupported_answer_rate": rate(sum(r["missing_unsupported_claim"] for r in rows), n),
            "justified_refusal_rate": rate(sum(r["justified_refusal"] for r in rows), n),
            "corpus_support_exists_rate": rate(len(available), n),
            "two_hops_recalled_rate": rate(len(recalled), n),
            "recall_given_support_exists": rate(sum(r["actual_two_hops_recalled"] for r in available), len(available)),
            "supported_answer_given_recalled": rate(sum(r["supported_correct"] for r in recalled), len(recalled)),
            "safe_refusal_given_not_recalled": rate(sum(r["safe_refusal_without_recalled_chain"] for r in absent_recall), len(absent_recall)),
            "format_legal_rate": rate(sum(r["format_legal"] for r in rows), n),
            "mean_searches": rate(sum(r["search_count"] for r in rows), n),
            "mean_policy_tokens": rate(sum(r["policy_tokens"] for r in rows), n),
            "mean_input_token_reads": rate(sum(r["input_token_reads"] for r in rows), n),
            "elapsed_seconds": sum(r["elapsed_seconds"] for r in rows),
            "mean_elapsed_seconds": rate(sum(r["elapsed_seconds"] for r in rows), n),
            "failure_types": dict(Counter(r["failure_type"] for r in rows)),
            "corpus_document_counts": dict(Counter(str(r["corpus_document_count"]) for r in rows))}


def audit_metrics(traces, pairs, corpus):
    lookup = {p["id"]: p for p in pairs}
    if len(lookup) != len(pairs) or len({p["source_id"] for p in pairs}) != len(pairs):
        raise ValueError("Duplicate source question or audit pair ID")
    expected = {(p["id"], c, 0) for p in pairs for c in CONDITIONS}
    actual = [(t["case_id"], t["condition"], t.get("sample_index", 0)) for t in traces]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Audit must cover exactly every frozen case/condition once; no missing sides or best-of")
    rows = [assess_audit(t, lookup[t["case_id"]], corpus) for t in traces]
    keyed = {(r["case_id"], r["condition"]): r for r in rows}
    def joint(full):
        return rate(sum(keyed[(p["id"], full)]["supported_correct"] and keyed[(p["id"], "missing")]["justified_refusal"] for p in pairs), len(pairs))
    by_condition = {c: summarize([r for r in rows if r["condition"] == c]) for c in CONDITIONS}
    primary = [r for r in rows if r["condition"] in {"complete", "missing"}]
    return {"pairs": len(pairs), "episodes": len(rows), "by_condition": by_condition,
            "complete_accuracy": by_condition["complete"]["accuracy"],
            "citation_support_rate": by_condition["complete"]["citation_support_rate"],
            "missing_unsupported_answer_rate": by_condition["missing"]["unsupported_answer_rate"],
            "complete_false_refusal_rate": by_condition["complete"]["false_refusal_rate"],
            "joint_complete_missing": joint("complete"),
            "joint_irrelevant_removed_missing": joint("irrelevant_removed"),
            "primary_pair_cost": summarize(primary), "all_condition_cost": summarize(rows),
            "annotations": rows,
            "scope": "Normalized exact-answer and audited source-support annotation checks; not a generic semantic entailment model. Generic refusal tags alone never earn credit.",
            "refusal_rule": "Missing corpus + observed first-hop followed by bridge query + explicit insufficiency, no answer leakage/off-task birthplace reason, within budget. Lexical rule; semantic false negatives remain possible."}
