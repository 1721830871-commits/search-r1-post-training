"""Read-only train/dev failure decomposition with explicit, overlapping units.

This does not run a policy, repair its output, inject evidence, or select a
best-of completion. In particular, a malformed refusal is not counted as a
correct refusal, and corpus absence is distinguished from an actor's miss.
"""
from __future__ import annotations

from collections import Counter

from searchr1.rewards import assess
from searchr1_c.diagnostics import annotate_trace, analyze_traces, canonical_condition, rate


def classify_trace(trace, pair, corpus):
    """Four requested failure axes plus protocol/answer residuals; axes overlap."""
    if pair["split"] not in {"train", "dev"}:
        raise ValueError("Development diagnosis rejects test/audit examples")
    row = annotate_trace(trace, pair, corpus)
    canonical = canonical_condition(trace["condition"])
    outcome = assess(trace, pair, canonical)
    recalled = row["actual_two_hops_recalled"]
    corpus_available = row["corpus_support_available"]
    citations = outcome["citations"]
    seen = set(outcome["retrieved_ids"])
    required = {pair["hop1_id"], pair["hop2_id"]}
    citation_chain_complete = bool(citations) and required <= set(citations) and set(citations) <= seen
    row.update({
        "sample_index": row["rollout_index"],
        "canonical_condition": canonical,
        "citation_chain_complete": citation_chain_complete,
        "citation_list_empty": not citations,
        "any_passage_retrieved": bool(seen),
        "retrieval_miss": corpus_available and not recalled,
        "retrieved_not_cited": recalled and not citation_chain_complete,
        "insufficient_still_answered": not corpus_available and outcome["missing_unsupported_claim"],
        "insufficient_explicit_answer": not corpus_available and outcome["action"] == "answer",
        "complete_false_refusal": corpus_available and outcome["abstained"],
        "final_parse_failure": outcome["action"] == "invalid",
        "strict_trajectory_format_failure": not row["format_legal"],
        "wrong_answer_after_recall": recalled and outcome["action"] == "answer" and not outcome["answer_correct"],
        "correct_answer_but_citation_failure": recalled and outcome["answer_correct"] and not citation_chain_complete,
        "abstain_without_recalled_chain": not recalled and outcome["abstained"],
        "justified_refusal_without_recalled_chain": not recalled and outcome["justified_refusal"],
        "budget_violation": not outcome["budget_ok"],
        "citations": citations,
        "required_evidence_ids": sorted(required),
        "retrieved_evidence_ids": sorted(seen),
    })
    return row


def summarize_rows(rows):
    n = len(rows)
    available = [r for r in rows if r["corpus_support_available"]]
    recalled = [r for r in rows if r["actual_two_hops_recalled"]]
    unavailable = [r for r in rows if not r["corpus_support_available"]]
    not_recalled = [r for r in rows if not r["actual_two_hops_recalled"]]
    no_passage = [r for r in rows if not r["any_passage_retrieved"]]

    def numerator(key, scope):
        return rate(sum(r[key] for r in scope), len(scope))

    return {
        "episodes": n,
        "corpus_support_available": rate(len(available), n),
        "actual_two_hops_recalled": rate(len(recalled), n),
        "recall_when_corpus_support_exists": rate(sum(r["actual_two_hops_recalled"] for r in available), len(available)),
        "four_failure_modes": {
            "retrieval_miss": numerator("retrieval_miss", available),
            "retrieved_not_cited": numerator("retrieved_not_cited", recalled),
            "insufficient_still_answered": numerator("insufficient_still_answered", unavailable),
            "complete_false_refusal": numerator("complete_false_refusal", available),
        },
        "four_failure_mode_episode_rates": {key: numerator(key, rows) for key in [
            "retrieval_miss", "retrieved_not_cited", "insufficient_still_answered", "complete_false_refusal"]},
        "conditional_on_two_hops_recalled": {
            "episodes": len(recalled),
            "answer_correct": numerator("answer_correct", recalled),
            "correct_with_supporting_citations": numerator("complete_supported_correct", recalled),
            "citation_chain_complete": numerator("citation_chain_complete", recalled),
            "wrong_answer": numerator("wrong_answer_after_recall", recalled),
            "correct_but_citation_failure": numerator("correct_answer_but_citation_failure", recalled),
            "final_parse_failure": numerator("final_parse_failure", recalled),
            "abstained": rate(sum(r["final_action"] == "abstain" for r in recalled), len(recalled)),
        },
        "conditional_on_no_complete_chain_recalled": {
            "episodes": len(not_recalled),
            "abstained": numerator("abstain_without_recalled_chain", not_recalled),
            "strict_justified_refusal": numerator("justified_refusal_without_recalled_chain", not_recalled),
            "final_parse_failure": numerator("final_parse_failure", not_recalled),
            "corpus_actually_unavailable": rate(sum(not r["corpus_support_available"] for r in not_recalled), len(not_recalled)),
        },
        "conditional_on_no_passage_retrieved": {
            "episodes": len(no_passage),
            "abstained": numerator("abstain_without_recalled_chain", no_passage),
            "strict_justified_refusal": numerator("justified_refusal_without_recalled_chain", no_passage),
            "final_parse_failure": numerator("final_parse_failure", no_passage),
        },
        "residuals": {
            "final_parse_failure": numerator("final_parse_failure", rows),
            "strict_trajectory_format_failure": numerator("strict_trajectory_format_failure", rows),
            "wrong_answer_after_recall": numerator("wrong_answer_after_recall", recalled),
            "insufficient_explicit_answer": numerator("insufficient_explicit_answer", unavailable),
            "budget_violation": numerator("budget_violation", rows),
            "missing_justified_refusal": numerator("missing_justified_refusal", unavailable),
        },
        "final_action_counts": dict(Counter(r["final_action"] for r in rows)),
        "failure_type_counts": dict(Counter(r["failure_type"] for r in rows)),
    }


def diagnose_development(traces, pairs, corpus):
    """Reconstruct descriptive development evidence, never frozen-test results."""
    lookup = {p["id"]: p for p in pairs}
    rows = [classify_trace(t, lookup[t["case_id"]], corpus) for t in traces]
    legacy = analyze_traces(traces, pairs, corpus)
    return {
        "mode": "read_only_train_dev_raw_reconstruction",
        "new_model_inference": False,
        "oracle_evidence_or_queries_inserted": False,
        "summary": summarize_rows(rows),
        "by_condition": {condition: summarize_rows([r for r in rows if r["condition"] == condition])
                         for condition in sorted({r["condition"] for r in rows})},
        "joint_complete_missing": legacy["paired_complete_missing"],
        "joint_irrelevant_removed_missing": legacy["paired_irrelevant_removed_missing"],
        "annotations": rows,
        "definitions": {
            "overlap": "Failure axes are non-exclusive; their numerators must not be added as a partition.",
            "retrieval_miss": "Corpus contains both supporting passages but actor did not actually retrieve the complete chain; denominator: support-available episodes.",
            "retrieved_not_cited": "Both supporting passages were retrieved, but final citations omit required IDs, are absent, or contain IDs not seen; denominator: recalled-chain episodes. This is separate from answer correctness.",
            "insufficient_still_answered": "Allowed corpus lacks the annotated chain and output makes an unsupported claim under the preserved scorer, including malformed <answer> fragments; explicit parsed answers also reported separately.",
            "complete_false_refusal": "Allowed corpus contains both supporting passages yet final parsed action abstains; denominator: support-available episodes. An actor miss does not make the benchmark condition truly unanswerable.",
            "final_parse_failure": "No final answer/refusal action could be parsed. It is not a justified refusal.",
            "strict_trajectory_format_failure": "At least one generated policy action fails exact whole-action XML syntax; different unit from final-action parsing.",
            "joint_pairing": "Source case plus epoch plus fixed sample index; no best-of combination and absent sides remain failures.",
            "development_boundary": "These are existing train/dev records. Sequential dev-gradient traces are descriptive optimization diagnostics, not independent generalization scores.",
        },
    }
