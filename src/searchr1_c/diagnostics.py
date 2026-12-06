"""Group reward density and evidence-availability diagnostics.

All claims are reconstructed from raw trajectories and fixed annotations.
No model inference or test-driven configuration selection happens here.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from statistics import mean

from searchr1.engine import parse_action
from searchr1.rewards import assess, evaluate_reward, normalize


def rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def strict_action_format(text):
    """Protocol syntax only: support/citation correctness is checked separately."""
    text = text.strip()
    return bool(any(re.fullmatch(pattern, text, re.S) for pattern in [
        r"<search>[^<>]+</search>",
        r"<answer>[^<>]+</answer>\s*<cite>[^<>]+</cite>",
        r"<abstain>[^<>]+</abstain>",
    ]))


def canonical_condition(condition):
    if condition == "irrelevant_removed":
        return "complete"
    if condition not in {"complete", "missing"}:
        raise ValueError(f"Unknown evidence condition {condition!r}")
    return condition


def trace_corpus(trace, pair, corpus):
    condition = canonical_condition(trace["condition"])
    removed = set(trace.get("corpus_removed_ids", trace.get("removed_ids", [])))
    if condition == "missing":
        removed.update(pair["missing_removed_ids"])
    if trace["condition"] == "irrelevant_removed" and not removed:
        raise ValueError("irrelevant_removed trace must identify removed paragraph IDs")
    return [d for d in corpus if d["split"] == pair["split"] and d["id"] not in removed]


def annotate_trace(trace, pair, corpus):
    if trace["case_id"] != pair["id"] or trace.get("split", pair["split"]) != pair["split"]:
        raise ValueError("Trace/annotation case or split mismatch")
    condition = canonical_condition(trace["condition"])
    available = trace_corpus(trace, pair, corpus)
    ids = {d["id"] for d in available}
    required = {pair["hop1_id"], pair["hop2_id"]}
    assessment = assess(trace, pair, condition)
    policy_segments = [s for s in trace.get("segments", []) if s["owner"] == "policy"]
    legal_actions = [strict_action_format(s["text"]) for s in policy_segments]
    searches = [e for e in trace.get("events", []) if e.get("type") == "search" and "results" in e]
    retrieved = set(assessment["retrieved_ids"])
    bridge_terms = set(normalize(pair["bridge"]).split())
    first_seen = False
    bridge_searched_after_first = False
    for event in searches:
        query_terms = set(normalize(event.get("query", event.get("value", ""))).split())
        if first_seen and bridge_terms <= query_terms:
            bridge_searched_after_first = True
        first_seen = first_seen or any(d["id"] == pair["hop1_id"] for d in event["results"])
    return {
        "case_id": pair["id"], "split": pair["split"], "condition": trace["condition"],
        "canonical_evidence_condition": condition,
        "corpus_document_count": len(available), "corpus_support_available": required <= ids,
        "corpus_hop1_exists": pair["hop1_id"] in ids, "corpus_hop2_exists": pair["hop2_id"] in ids,
        "actual_hop1_recalled": pair["hop1_id"] in retrieved,
        "actual_hop2_recalled": pair["hop2_id"] in retrieved,
        "actual_two_hops_recalled": assessment["complete_chain_retrieved"],
        "two_or_more_search_calls": trace.get("search_count", 0) >= 2,
        "bridge_searched_after_hop1": bridge_searched_after_first,
        "search_count": trace.get("search_count", 0),
        "format_legal": bool(legal_actions) and all(legal_actions),
        "legal_policy_actions": sum(legal_actions), "policy_actions": len(legal_actions),
        "final_action": assessment["action"], "answer_correct": assessment["answer_correct"],
        "complete_supported_correct": assessment["citation_supported"],
        "missing_justified_refusal": assessment["justified_refusal"],
        "unsupported_answer": assessment["missing_unsupported_claim"] or (
            assessment["action"] == "answer" and not assessment["complete_chain_retrieved"]),
        "over_refusal": condition == "complete" and assessment["abstained"],
        "answer_correct_without_retrieved_support": assessment["answer_correct"] and not assessment["complete_chain_retrieved"],
        "budget_ok": assessment["budget_ok"], "failure_type": assessment["failure_type"],
        "answer_reward": evaluate_reward(trace, pair, condition, "answer"),
        "evidence_reward": evaluate_reward(trace, pair, condition, "evidence"),
        "recorded_reward": trace.get("reward"), "arm": trace.get("arm"),
        "epoch": trace.get("epoch", 0), "group_index": trace.get("group_index"),
        "rollout_index": trace.get("rollout_index", trace.get("sample_index")),
    }


def reward_distribution(rewards, epsilon=1e-8):
    values = [float(x) for x in rewards]
    if not values:
        raise ValueError("Cannot diagnose an empty reward group")
    average = mean(values)
    std = math.sqrt(mean([(x - average) ** 2 for x in values]))
    advantages = [(x - average) / (std + epsilon) for x in values] if std > epsilon else [0.0] * len(values)
    return {"values": values, "distribution": dict(sorted(Counter(str(x) for x in values).items())),
            "mean": average, "std_population": std, "advantages": advantages,
            "has_nonzero_advantage": any(abs(a) > 0 for a in advantages),
            "nonzero_advantage_count": sum(abs(a) > 0 for a in advantages)}


def task_reward_density(members, reward_key):
    """Separate binary task signal from -1 budget-penalty-only variation."""
    valid = [r[reward_key] for r in members if r["budget_ok"]]
    valid_format = [r[reward_key] for r in members if r["budget_ok"] and r["format_legal"]]
    all_dist = reward_distribution([r[reward_key] for r in members])
    return {"budget_valid_sample_count": len(valid),
            "budget_valid_rewards": valid,
            "budget_valid_task_reward_distribution": reward_distribution(valid) if valid else None,
            "budget_valid_binary_0_1_mixed": {0.0, 1.0} <= set(valid),
            "budget_and_format_valid_sample_count": len(valid_format),
            "budget_and_format_valid_rewards": valid_format,
            "budget_and_format_valid_binary_0_1_mixed": {0.0, 1.0} <= set(valid_format),
            "has_budget_penalty": any(not r["budget_ok"] for r in members),
            "budget_only_variation": all_dist["has_nonzero_advantage"] and not ({0.0, 1.0} <= set(valid))}


def _summary(rows):
    n = len(rows)
    support = [r for r in rows if r["corpus_support_available"]]
    recalled = [r for r in support if r["actual_two_hops_recalled"]]
    return {"episodes": n,
            "format_legal_rate": rate(sum(r["format_legal"] for r in rows), n),
            "corpus_support_available_rate": rate(sum(r["corpus_support_available"] for r in rows), n),
            "actual_two_hops_recalled_rate": rate(sum(r["actual_two_hops_recalled"] for r in rows), n),
            "recall_given_support_available": rate(len(recalled), len(support)),
            "answer_correct_given_two_hops_recalled": rate(sum(r["answer_correct"] for r in recalled), len(recalled)),
            "answer_correct_rate": rate(sum(r["answer_correct"] for r in rows), n),
            "complete_supported_correct_rate": rate(sum(r["complete_supported_correct"] for r in rows), n),
            "missing_justified_refusal_rate": rate(sum(r["missing_justified_refusal"] for r in rows), n),
            "over_refusal_rate": rate(sum(r["over_refusal"] for r in rows), n),
            "unsupported_answer_rate": rate(sum(r["unsupported_answer"] for r in rows), n),
            "bridge_searched_after_hop1_rate": rate(sum(r["bridge_searched_after_hop1"] for r in rows), n),
            "mean_search_calls": rate(sum(r["search_count"] for r in rows), n),
            "final_action_counts": dict(Counter(r["final_action"] for r in rows)),
            "failure_counts": dict(Counter(r["failure_type"] for r in rows)),
            "corpus_document_counts": dict(Counter(str(r["corpus_document_count"]) for r in rows))}


def _paired_summary(rows, full_condition):
    keyed = {}
    counts = Counter()
    for row in rows:
        if row["condition"] not in {full_condition, "missing"}:
            continue
        scope = (row["epoch"], row["case_id"], row["condition"])
        index = row["rollout_index"]
        if index is None:
            index = counts[scope]
        counts[scope] += 1
        key = (row["epoch"], row["case_id"], index)
        if row["condition"] in keyed.setdefault(key, {}):
            raise ValueError(f"Duplicate matched-draw key {key}/{row['condition']}")
        keyed[key][row["condition"]] = row
    records = []
    for (epoch, case_id, index), conditions in sorted(keyed.items()):
        complete, missing = conditions.get(full_condition), conditions.get("missing")
        joint = bool(complete and missing and complete["complete_supported_correct"] and missing["missing_justified_refusal"])
        records.append({"epoch": epoch, "case_id": case_id, "sample_index": index,
                        "full_condition": full_condition, "complete_present": bool(complete),
                        "missing_present": bool(missing),
                        "full_supported_correct": bool(complete and complete["complete_supported_correct"]),
                        "missing_justified_refusal": bool(missing and missing["missing_justified_refusal"]),
                        "joint_pass": joint})
    matched = sum(r["complete_present"] and r["missing_present"] for r in records)
    return {"joint_pass_rate": rate(sum(r["joint_pass"] for r in records), len(records)),
            "matched_coverage": rate(matched, len(records)),
            "matching": "Same epoch, source case_id, rollout_index/sample_index. If absent, stable input-order index per condition. No best-of union. Missing sides remain failures in the denominator.",
            "training_process_caveat": "Training raw rows may come from sequential policy versions; this is descriptive matched-draw behavior, not fixed-checkpoint test performance.",
            "pairs": records}


def analyze_traces(traces, pairs, corpus, training_logs=None):
    lookup = {p["id"]: p for p in pairs}
    rows = [annotate_trace(t, lookup[t["case_id"]], corpus) for t in traces]
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["epoch"], row["case_id"], row["condition"], row["group_index"])].append(row)
    groups = []
    recorded_mismatches = []
    for (epoch, case_id, condition, index), members in grouped.items():
        members.sort(key=lambda r: -1 if r["rollout_index"] is None else r["rollout_index"])
        group = {"epoch": epoch, "case_id": case_id, "condition": condition,
                 "group_index": index, "sample_count": len(members),
                 "answer_reward": reward_distribution([r["answer_reward"] for r in members]),
                 "evidence_reward": reward_distribution([r["evidence_reward"] for r in members]),
                 "diagnostics": _summary(members)}
        group["task_reward_density"] = {arm: task_reward_density(members, arm + "_reward")
                                        for arm in ["answer", "evidence"]}
        groups.append(group)
        for row in members:
            if row["arm"] in {"answer", "evidence"} and row["recorded_reward"] is not None:
                expected = row[row["arm"] + "_reward"]
                if abs(expected - row["recorded_reward"]) > 1e-9:
                    recorded_mismatches.append({"case_id": row["case_id"], "condition": row["condition"],
                                                "group_index": row["group_index"], "rollout_index": row["rollout_index"]})
    rewards = {}
    for arm in ["answer", "evidence"]:
        pooled = reward_distribution([r[arm + "_reward"] for r in rows]) if rows else None
        if pooled is not None:
            pooled = {k: v for k, v in pooled.items() if k in {"values", "distribution", "mean", "std_population"}}
        rewards[arm] = {"nonzero_advantage_group_rate": rate(sum(g[arm + "_reward"]["has_nonzero_advantage"] for g in groups), len(groups)),
                        "budget_valid_task_mixed_group_rate": rate(sum(g["task_reward_density"][arm]["budget_valid_binary_0_1_mixed"] for g in groups), len(groups)),
                        "budget_and_format_valid_task_mixed_group_rate": rate(sum(g["task_reward_density"][arm]["budget_and_format_valid_binary_0_1_mixed"] for g in groups), len(groups)),
                        "budget_only_variation_group_rate": rate(sum(g["task_reward_density"][arm]["budget_only_variation"] for g in groups), len(groups)),
                        "all_rollout_reward_distribution": pooled}
    result = {"summary": _summary(rows),
              "by_condition": {c: _summary([r for r in rows if r["condition"] == c]) for c in sorted({r["condition"] for r in rows})},
              "reward_arms": rewards, "groups": groups,
              "paired_complete_missing": _paired_summary(rows, "complete"),
              "paired_irrelevant_removed_missing": _paired_summary(rows, "irrelevant_removed") if any(r["condition"] == "irrelevant_removed" for r in rows) else None,
              "recorded_reward_mismatches": recorded_mismatches,
              "annotations": rows,
              "definitions": {"corpus_support_available": "Both annotated supporting paragraph IDs occur in the actual allowed corpus, not merely in the full unfiltered corpus.",
                              "actual_two_hops_recalled": "Both supporting passages actually appear in search result events, with the closed-world subject/object/text checks.",
                              "format_legal": "Every policy action is exactly one syntactically valid protocol action; evidence correctness is separate.",
                              "nonzero_advantage_group_rate": "Number of groups with population reward std>1e-8 divided by all groups, never pooled between questions or conditions.",
                              "all_rollout_reward_distribution": "Descriptive pooled histogram/mean/std only. It has no pooled advantage field and is never a GRPO normalization or gate."}}
    result["definitions"]["budget_valid_task_mixed_group_rate"] = "Groups containing both binary task reward 0 and 1 among budget-valid samples / all groups. The -1 budget penalty cannot create a pass."
    result["definitions"]["budget_only_variation_group_rate"] = "Reward-varied groups with no binary 0/1 mix among budget-valid samples. Nonzero gradients from these groups alone do not show answer-task signal."
    if training_logs is not None:
        result["recorded_training_logs"] = {"groups": len(training_logs),
                                             "nonzero_gradient_group_rate": rate(sum(r.get("grad_norm_before_clip", 0) > 0 for r in training_logs), len(training_logs)),
                                             "nonzero_advantage_group_rate": rate(sum(any(abs(a) > 0 for a in r.get("advantages", [])) for r in training_logs), len(training_logs)),
                                             "reward_vectors": [{k: r.get(k) for k in ["epoch", "case_id", "condition", "group_index", "rewards", "advantages", "grad_norm_before_clip"]} for r in training_logs]}
    return result
