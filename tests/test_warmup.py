import pytest

from searchr1.warmup import teacher_actions


def test_sft_teacher_refuses_dev_and_test_supervision():
    for split in ["dev", "test"]:
        with pytest.raises(ValueError, match="train examples only"):
            teacher_actions({"split": split}, "complete")


def test_sft_teacher_uses_same_queries_and_only_changes_evidence_dependent_final_action():
    pair = {"split": "train", "entity": "Example Book", "bridge": "Example Author",
            "answer": "Example City", "hop1_id": "e1", "hop2_id": "e2"}
    complete = teacher_actions(pair, "complete")
    missing = teacher_actions(pair, "missing")
    assert complete[:2] == missing[:2]
    assert complete[2] == "<answer>Example City</answer><cite>e1,e2</cite>"
    assert "Example Author" in missing[2]
    assert "Example City" not in missing[2]
    assert missing[2].startswith("<abstain>")
