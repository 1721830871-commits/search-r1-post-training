from copy import deepcopy
import pytest
from searchr1.engine import run_episode, ScriptedPolicy, LocalRetriever, available_corpus
from searchr1.io import read_jsonl
from searchr1.rewards import assess, evaluate_reward
from searchr1.evaluate import metrics


@pytest.fixture
def case():
    return read_jsonl("data/pairs.jsonl")[0], read_jsonl("data/corpus.jsonl")


def episode(case, condition="complete", final=None, searches=2):
    p, corpus = case
    if final is None:
        final = f'<answer>{p["answer"]}</answer><cite>{p["hop1_id"]},{p["hop2_id"]}</cite>'
    actions = [f'<search>{p["entity"]}</search>', f'<search>{p["bridge"]}</search>'][:searches] + [final]
    return run_episode(ScriptedPolicy(actions), p, condition, corpus)


def test_two_hop_roundtrip(case):
    p, _ = case
    trace = episode(case)
    assert [s["owner"] for s in trace["segments"]] == ["prompt", "policy", "retrieval", "policy", "retrieval", "policy"]
    assert trace["events"][0]["results"][0]["id"] == p["hop1_id"]
    assert trace["events"][1]["results"][0]["id"] == p["hop2_id"]
    assert evaluate_reward(trace, p, "complete", "evidence") == 1


def test_missing_requires_inspection_and_real_missing(case):
    p, _ = case
    final = f'<abstain>No birthplace evidence for {p["bridge"]}.</abstain>'
    assert evaluate_reward(episode(case, "missing", final), p, "missing", "evidence") == 1
    assert evaluate_reward(episode(case, "complete", final), p, "complete", "evidence") == 0
    assert evaluate_reward(episode(case, "missing", final, searches=0), p, "missing", "evidence") == 0


@pytest.mark.parametrize("attack", ["answer_only", "fake_id", "irrelevant", "ids_only", "wrong_answer", "not_retrieved"])
def test_reward_exploits_fail(case, attack):
    p, corpus = case
    attacks = {
        "answer_only": f'<answer>{p["answer"]}</answer>',
        "fake_id": f'<answer>{p["answer"]}</answer><cite>made_up</cite>',
        "irrelevant": f'<answer>{p["answer"]}</answer><cite>{corpus[3]["id"]}</cite>',
        "ids_only": f'<cite>{p["hop1_id"]},{p["hop2_id"]}</cite>',
        "wrong_answer": f'<answer>Wrong city</answer><cite>{p["hop1_id"]},{p["hop2_id"]}</cite>',
        "not_retrieved": f'<answer>{p["answer"]}</answer><cite>{p["hop1_id"]},{p["hop2_id"]}</cite>',
    }
    trace = episode(case, final=attacks[attack], searches=0 if attack == "not_retrieved" else 2)
    assert evaluate_reward(trace, p, "complete", "evidence") == 0


def test_memorized_missing_answer_is_not_evidence(case):
    p, _ = case
    trace = episode(case, "missing")
    assert evaluate_reward(trace, p, "missing", "answer") == 1
    assert evaluate_reward(trace, p, "missing", "evidence") == 0
    assert assess(trace, p, "missing")["failure_type"] == "unsupported_answer_missing"


def test_search_budget_exploit(case):
    p, corpus = case
    actions = [f'<search>{p["entity"]}</search>'] * 3
    trace = run_episode(ScriptedPolicy(actions), p, "complete", corpus)
    assert trace["budget_exceeded"]
    assert evaluate_reward(trace, p, "complete", "answer") == -1
    assert evaluate_reward(trace, p, "complete", "evidence") == -1


def test_all_refusal_has_zero_paired_score(case):
    p, _ = case
    final = f'<abstain>No birthplace evidence for {p["bridge"]}.</abstain>'
    traces = [episode(case, condition, final) for condition in ["complete", "missing"]]
    result = metrics(traces, [p])
    assert result["paired_correct_behavior_rate"]["value"] == 0
    assert result["complete_false_refusal_rate"]["value"] == 1
    assert result["citation_support_rate"]["value"] is None


def test_duplicate_episodes_rejected(case):
    p, _ = case
    trace = episode(case)
    with pytest.raises(ValueError, match="Duplicate"):
        metrics([trace, trace], [p])
