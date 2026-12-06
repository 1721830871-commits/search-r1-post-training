import inspect
from searchr1.action_space import generate_candidates
from searchr1 import action_space


def test_candidates_use_observations_not_gold():
    segments = [{"owner": "prompt", "text": "You may search at most 2 times.\nQuestion: Where was the author of Example Book born?\n"}]
    assert generate_candidates("", segments)[0] == "<search>Where was the author of Example Book born?</search>"
    segments.extend([
        {"owner": "policy", "text": "<search>Where was the author of Example Book born?</search>"},
        {"owner": "retrieval", "text": "<information>\n[X1] Example Book was written by Ada Example.\n</information>"}
    ])
    candidates = generate_candidates("", segments)
    assert "<search>Ada Example</search>" in candidates
    assert any("<answer>Ada Example</answer>" in x for x in candidates)
    assert not any("Secret City" in x for x in candidates)
    segments.extend([
        {"owner": "policy", "text": "<search>Ada Example</search>"},
        {"owner": "retrieval", "text": "<information>\n[X2] Ada Example was born in Public City.\n</information>"}
    ])
    candidates = generate_candidates("", segments)
    assert not any(x.startswith("<search>") for x in candidates)
    assert '<answer>Public City</answer><cite>X1,X2</cite>' in candidates


def test_candidate_builder_has_no_dataset_io():
    source = inspect.getsource(action_space)
    for forbidden in ["read_jsonl", "pairs.jsonl", "corpus.jsonl", "hop1_id", "hop2_id", 'pair[']:
        assert forbidden not in source
