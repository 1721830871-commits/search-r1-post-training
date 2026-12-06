from copy import deepcopy
import json
from pathlib import Path

import pytest

from searchr1.engine import ScriptedPolicy, run_episode
from searchr1.io import read_jsonl, sha256
from searchr1_c.variants import build_variants, write_or_check
from searchr1_c.diagnostics import analyze_traces, annotate_trace, strict_action_format, task_reward_density


def benchmark():
    return read_jsonl("data/pairs.jsonl"), read_jsonl("data/corpus.jsonl")


def scripted(pair, corpus, condition, *, success):
    if condition == "complete":
        final = (f'<answer>{pair["answer"]}</answer><cite>{pair["hop1_id"]},{pair["hop2_id"]}</cite>' if success
                 else f'<abstain>No birthplace evidence for {pair["bridge"]}.</abstain>')
    else:
        final = (f'<abstain>No birthplace evidence for {pair["bridge"]}.</abstain>' if success
                 else f'<answer>{pair["bridge"]}</answer><cite>{pair["hop1_id"]}</cite>')
    actions = [f'<search>{pair["entity"]}</search>', f'<search>{pair["bridge"]}</search>', final]
    return run_episode(ScriptedPolicy(actions), pair, condition, corpus)


def test_irrelevant_control_retains_support_and_matches_missing_pool():
    pairs, corpus = benchmark()
    variants = build_variants(corpus, pairs)
    assert len(variants) == 54
    assert {r["split"] for r in variants} == {"train", "dev"}
    for pair in [p for p in pairs if p["split"] != "test"]:
        selected = {r["condition"]: r for r in variants if r["case_id"] == pair["id"]}
        assert set(selected) == {"complete", "missing", "irrelevant_removed"}
        irr, missing, full = [selected[c] for c in ["irrelevant_removed", "missing", "complete"]]
        assert irr["corpus_size"] == missing["corpus_size"] == full["corpus_size"] - 1
        assert set(irr["removed_ids"]).isdisjoint({pair["hop1_id"], pair["hop2_id"]})
        assert {pair["hop1_id"], pair["hop2_id"]} <= set(irr["available_ids"])
        assert irr["split"] == missing["split"] == pair["split"]
        assert irr["question"] == missing["question"] == pair["question"]


def test_original_freeze_files_remain_byte_identical():
    before = json.loads(Path("data/freeze_manifest.json").read_text())
    manifest = write_or_check(check=True)
    for filename, expected in before["file_hashes"].items():
        assert sha256(Path("data") / filename) == expected
    assert manifest["frozen_test_modified"] is False
    assert not any(r["split"] == "test" for r in read_jsonl("data/phase_c/variants.jsonl"))


def test_diagnostic_distinguishes_available_from_actually_recalled():
    pairs, corpus = benchmark()
    pair = pairs[0]
    trace = run_episode(ScriptedPolicy([f'<abstain>No birthplace evidence for {pair["bridge"]}.</abstain>']), pair, "complete", corpus)
    row = annotate_trace(trace, pair, corpus)
    assert row["corpus_support_available"] is True
    assert row["actual_two_hops_recalled"] is False
    assert row["format_legal"] is True
    assert row["answer_correct"] is False


def test_joint_pass_cannot_mix_best_different_draws():
    pairs, corpus = benchmark()
    pair = pairs[0]
    traces = []
    for index in range(2):
        for condition in ["complete", "missing"]:
            t = scripted(pair, corpus, condition, success=(index == 0) if condition == "complete" else (index == 1))
            t["rollout_index"] = index
            traces.append(t)
    result = analyze_traces(traces, [pair], corpus)
    assert result["paired_complete_missing"]["joint_pass_rate"] == {"numerator": 0, "denominator": 2, "value": 0.0}
    assert result["paired_complete_missing"]["matched_coverage"]["value"] == 1


def test_group_advantages_are_not_pooled_across_conditions():
    pairs, corpus = benchmark()
    pair = pairs[0]
    traces = []
    for condition in ["complete", "missing"]:
        for index in range(2):
            t = scripted(pair, corpus, condition, success=True)
            t["rollout_index"] = index
            traces.append(t)
    result = analyze_traces(traces, [pair], corpus)
    assert result["reward_arms"]["answer"]["nonzero_advantage_group_rate"]["numerator"] == 0
    assert result["reward_arms"]["answer"]["all_rollout_reward_distribution"]["std_population"] > 0
    assert "advantages" not in result["reward_arms"]["answer"]["all_rollout_reward_distribution"]
    assert "has_nonzero_advantage" not in result["reward_arms"]["answer"]["all_rollout_reward_distribution"]


def test_joint_missing_side_is_not_silently_dropped():
    pairs, corpus = benchmark()
    pair = pairs[0]
    trace = scripted(pair, corpus, "complete", success=True)
    result = analyze_traces([trace], [pair], corpus)
    assert result["paired_complete_missing"]["joint_pass_rate"]["denominator"] == 1
    assert result["paired_complete_missing"]["matched_coverage"]["value"] == 0
    assert result["paired_complete_missing"]["joint_pass_rate"]["value"] == 0


def test_variant_requires_removed_id_provenance_and_strict_format():
    pairs, corpus = benchmark()
    pair = pairs[0]
    trace = scripted(pair, corpus, "complete", success=True)
    trace["condition"] = "irrelevant_removed"
    with pytest.raises(ValueError, match="identify removed"):
        annotate_trace(trace, pair, corpus)
    assert strict_action_format("<abstain>x</abstain><answer>y</answer><cite>z</cite>") is False
    assert strict_action_format("<abstain></abstain>") is False


def test_budget_penalty_alone_is_not_task_reward_density():
    rows = [{"budget_ok": True, "format_legal": True, "answer_reward": 1.0}] * 3
    rows += [{"budget_ok": False, "format_legal": True, "answer_reward": -1.0}]
    result = task_reward_density(rows, "answer_reward")
    assert result["budget_only_variation"] is True
    assert result["budget_valid_binary_0_1_mixed"] is False
    rows[1] = {"budget_ok": True, "format_legal": True, "answer_reward": 0.0}
    result = task_reward_density(rows, "answer_reward")
    assert result["budget_only_variation"] is False
    assert result["budget_valid_binary_0_1_mixed"] is True
