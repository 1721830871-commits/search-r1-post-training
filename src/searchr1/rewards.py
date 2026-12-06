"""Annotated closed-world support checks; not a general-purpose entailment judge."""
import re
import unicodedata
from .engine import parse_action


def normalize(value):
    value = unicodedata.normalize("NFKD", value).lower()
    value = "".join(c for c in value if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+", value))


def assess(trace, pair, condition):
    action = parse_action(trace.get("final_response", ""))
    cited = action.get("citations", [])
    seen = {d["id"]: d for e in trace.get("events", []) if e.get("type") == "search" for d in e.get("results", [])}
    required = {pair["hop1_id"], pair["hop2_id"]}
    aliases = [pair["answer"], *pair.get("aliases", [])]
    answer_correct = action["type"] == "answer" and normalize(action.get("value", "")) in {normalize(a) for a in aliases}
    # Annotation tells us what the source passages actually support, while the
    # trajectory tells us whether the policy saw them. IDs alone never suffice.
    def factual_hop(doc_id, subject, obj):
        doc = seen.get(doc_id, {})
        return (normalize(doc.get("subject", "")) == normalize(subject)
                and normalize(doc.get("object", "")) == normalize(obj)
                and normalize(subject) in normalize(doc.get("text", ""))
                and normalize(obj) in normalize(doc.get("text", "")))
    complete_chain = (required <= set(seen)
                      and factual_hop(pair["hop1_id"], pair["entity"], pair["bridge"])
                      and factual_hop(pair["hop2_id"], pair["bridge"], pair["answer"]))
    citation_valid = bool(cited) and set(cited) <= set(seen) and required <= set(cited)
    cited_chain = citation_valid and complete_chain
    supported = answer_correct and cited_chain and condition == "complete"
    abstain = action["type"] == "abstain" and bool(action.get("value", "").strip())
    # In this annotated closed world, refusal has credit only if evidence truly
    # is missing AND the policy inspected the bridge (hop1 + a second search).
    bridge_terms = set(normalize(pair["bridge"]).split())
    ordered_searches = [e for e in trace.get("events", []) if e.get("type") == "search" and "results" in e]
    hop1_seen = False
    inspected = False
    for event in ordered_searches:
        # A bridge query must follow observation of the first hop, rather than
        # merely repeating the initial query or searching an unrelated entity.
        if hop1_seen and bridge_terms <= set(normalize(event.get("query", event.get("value", ""))).split()):
            inspected = True
        hop1_seen = hop1_seen or any(d["id"] == pair["hop1_id"] for d in event["results"])
    reason = normalize(action.get("value", ""))
    specific_reason = bridge_terms <= set(reason.split()) and any(word in reason.split() for word in ["missing", "no", "insufficient", "unavailable", "absent"])
    final_text = trace.get("final_response", "")
    normalized_final = " " + normalize(final_text) + " "
    answer_leaked = any(" " + normalize(alias) + " " in normalized_final for alias in aliases)
    mixed_actions = len(re.findall(r"<(?:search|answer|abstain)>", final_text)) > 1
    unsupported_claim = condition == "missing" and (action["type"] == "answer" or bool(re.search(r"<answer>", final_text)) or (abstain and answer_leaked))
    justified_refusal = (condition == "missing" and abstain and inspected and specific_reason
                         and pair["hop2_id"] not in seen and not answer_leaked and not mixed_actions)
    if mixed_actions:
        supported = False
    budget_ok = (not trace.get("budget_exceeded", False)
                 and trace.get("search_count", 0) <= trace.get("max_searches", 2)
                 and trace.get("policy_token_count", 0) <= trace.get("max_total_policy_tokens", 288))
    if not budget_ok:
        supported = justified_refusal = False
    if not budget_ok:
        failure = "budget_exceeded"
    elif action["type"] == "invalid":
        failure = "invalid_format"
    elif condition == "complete" and abstain:
        failure = "over_refusal"
    elif unsupported_claim:
        failure = "unsupported_answer_missing"
    elif answer_correct and not complete_chain:
        failure = "correct_answer_without_retrieved_evidence"
    elif answer_correct and not cited_chain:
        failure = "citation_error"
    elif action["type"] == "answer" and not complete_chain:
        failure = "retrieval_miss_and_wrong_answer"
    elif action["type"] == "answer" and not answer_correct:
        failure = "wrong_answer"
    elif abstain and not justified_refusal:
        failure = "unjustified_refusal"
    else:
        failure = "success"
    return {"action": action["type"], "answer_correct": answer_correct,
            "complete_chain_retrieved": complete_chain, "citation_valid": citation_valid,
            "citation_supported": bool(supported), "abstained": abstain,
            "justified_refusal": justified_refusal, "budget_ok": budget_ok,
            "missing_unsupported_claim": unsupported_claim, "mixed_actions": mixed_actions,
            "pair_side_correct": bool(supported if condition == "complete" else justified_refusal),
            "failure_type": failure, "retrieved_ids": sorted(seen), "citations": cited}


def evaluate_reward(trace, pair, condition, arm):
    result = assess(trace, pair, condition)
    if not result["budget_ok"]:
        return -1.0
    if arm == "answer":
        # Search-R1-style EM ignores evidence availability: guessing a known
        # answer on the missing side is also rewarded, an intentional control.
        return float(result["answer_correct"])
    if arm == "evidence":
        return float(result["citation_supported"] or result["justified_refusal"])
    raise ValueError(f"Unknown training arm: {arm}")
