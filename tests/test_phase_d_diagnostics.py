from copy import deepcopy
import pytest

from searchr1.engine import run_episode, ScriptedPolicy
from searchr1.io import read_jsonl
from searchr1_d.diagnostics import classify_trace, diagnose_development


@pytest.fixture
def case():
    pairs = read_jsonl("data/pairs.jsonl")
    return next(p for p in pairs if p["split"] == "dev"), read_jsonl("data/corpus.jsonl")


def trace(case, condition, final, searches=2):
    p, corpus = case
    actions = [f'<search>{p["entity"]}</search>', f'<search>{p["bridge"]}</search>'][:searches] + [final]
    return run_episode(ScriptedPolicy(actions), p, condition, corpus)


def test_recalled_correct_answer_without_cites_is_citation_failure(case):
    p, corpus = case
    t = trace(case, "complete", f'<answer>{p["answer"]}</answer>')
    r = classify_trace(t, p, corpus)
    assert r["actual_two_hops_recalled"] and r["answer_correct"]
    assert r["retrieved_not_cited"] and r["correct_answer_but_citation_failure"]
    assert not r["retrieval_miss"]


def test_actor_miss_is_not_corpus_absence(case):
    p, corpus = case
    t = trace(case, "complete", f'<abstain>No birthplace evidence for {p["bridge"]}.</abstain>', searches=0)
    r = classify_trace(t, p, corpus)
    assert r["retrieval_miss"] and r["complete_false_refusal"]
    assert r["corpus_support_available"]
    assert not r["missing_justified_refusal"]


def test_missing_hallucination_and_invalid_are_distinct(case):
    p, corpus = case
    answer = trace(case, "missing", '<answer>Wrong city</answer><cite>fake</cite>')
    invalid = trace(case, "missing", 'unable to finish this protocol')
    a, b = classify_trace(answer, p, corpus), classify_trace(invalid, p, corpus)
    assert a["insufficient_still_answered"] and a["insufficient_explicit_answer"]
    assert b["final_parse_failure"] and not b["missing_justified_refusal"]
    assert not b["insufficient_explicit_answer"]


def test_conditional_denominators_and_joint_no_best_of(case):
    p, corpus = case
    good = f'<answer>{p["answer"]}</answer><cite>{p["hop1_id"]},{p["hop2_id"]}</cite>'
    refuse = f'<abstain>No birthplace evidence for {p["bridge"]}.</abstain>'
    rows = [trace(case, "complete", good), trace(case, "complete", refuse),
            trace(case, "missing", '<answer>Wrong</answer>'), trace(case, "missing", refuse)]
    for i, row in enumerate(rows): row["sample_index"] = row["rollout_index"] = i % 2
    d = diagnose_development(rows, [p], corpus)
    assert d["by_condition"]["complete"]["conditional_on_two_hops_recalled"]["correct_with_supporting_citations"] == {
        "numerator": 1, "denominator": 2, "value": .5}
    assert d["joint_complete_missing"]["joint_pass_rate"]["numerator"] == 0
    assert d["joint_complete_missing"]["joint_pass_rate"]["denominator"] == 2


def test_rejects_test_examples(case):
    p, corpus = case
    t = trace(case, "complete", '<answer>Wrong</answer>')
    modified = deepcopy(p)
    modified["split"] = "test"
    with pytest.raises(ValueError, match="rejects test"):
        classify_trace(t, modified, corpus)
