"""Synthetic, single-threaded CPU acceptance for the existing training CLI.

No LLM weights or training run are used. Subprocesses execute the same CLI and
loop with the narrowly scoped tensor/policy/episode boundaries in the fixture.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "tests/fixtures/phase_c_resume_cli.py"
MODE = "synthetic_resume_fixture_no_LLM"
OUTPUT_MODE = "SYNTHETIC_NO_PRETRAINED_MODEL_RESUME_ACCEPTANCE"


def read(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def fixture_data(work):
    data = work / "data"
    data.mkdir(parents=True)
    pairs = [{"id": f"synthetic_{n}", "split": "train", "family": f"fixture_{n}",
              "question": f"synthetic question {n}", "entity": f"fixture book {n}",
              "bridge": f"fixture author {n}", "answer": "synthetic answer",
              "hop1_id": "fixture_h1", "hop2_id": "fixture_h2",
              "missing_removed_ids": ["fixture_h2"]} for n in (1, 2)]
    corpus = [{"id": f"fixture_h{n}", "split": "train", "title": f"synthetic {n}",
               "text": f"synthetic evidence {n}"} for n in (1, 2)]
    for path, values in ((data / "pairs.jsonl", pairs), (data / "corpus.jsonl", corpus)):
        path.write_text("".join(json.dumps(row) + "\n" for row in values))
    write_json(data / "freeze_manifest.json", {"source_mode": MODE,
                                               "file_hashes": {}})
    synthetic_tokenizer = work / "SYNTHETIC_NO_PRETRAINED_MODEL"
    synthetic_tokenizer.mkdir()
    write_json(synthetic_tokenizer / "tokenizer_config.json", {
        "source_mode": MODE, "fixture_only": True,
        "synthetic_vocab_size": 8, "bos_token_id": 0,
        "note": "Metadata fingerprint fixture, not a usable HF tokenizer or model."})
    config = {"model_path": "SYNTHETIC_NO_PRETRAINED_MODEL", "seed": 271828,
              "temperature": 1.5, "top_p": 1, "top_k": 0, "beta": 0,
              "updates_per_group": 1, "weight_decay": 0, "group_size": 2,
              "epochs": 1, "learning_rate": 0.01, "max_searches": 2,
              "max_new_tokens": 4, "max_total_policy_tokens": 8,
              "max_context_tokens": 32, "retriever_top_k": 1,
              "clip_epsilon": 0.2, "max_grad_norm": 1.0,
              "pairs_path": str(data / "pairs.jsonl"),
              "corpus_path": str(data / "corpus.jsonl")}
    write_json(work / "config.json", config)


def cli(work, output, *extra, marker=None, expect_success=True, reset_rng=False,
        fail_final_save=False, fail_group4_pointer=False):
    command = [sys.executable, "-B", str(WRAPPER), "--config", str(work / "config.json"),
               "--arm", "answer", "--split", "train", "--output", str(output),
               "--device", "cpu", "--checkpoint-every-groups", "2", *extra]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"),
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
           "NUMEXPR_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONHASHSEED": "0",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "TOKENIZERS_PARALLELISM": "false"}
    if marker is not None:
        env["FIXTURE_POLICY_LOAD_SENTINEL"] = str(marker)
    if reset_rng:
        env["FIXTURE_RESET_RNG_ON_RESUME"] = "1"
    if fail_final_save:
        env["FIXTURE_FAIL_FINAL_SAVE"] = "1"
    if fail_group4_pointer:
        env["FIXTURE_FAIL_GROUP4_POINTER"] = "1"
    result = subprocess.run(command, cwd=work, env=env, text=True,
                            capture_output=True, timeout=20)
    receipts = work / "cli_receipts"
    receipts.mkdir(exist_ok=True)
    receipt = receipts / f"{len(list(receipts.glob('*.json'))):03d}.json"
    write_json(receipt, {
        "source_mode": OUTPUT_MODE, "actual_training_loop_entry": "searchr1_c.train",
        "pretrained_model_or_LLM_loaded": False, "single_CPU_thread": True,
        "argv": command, "cwd": str(work), "returncode": result.returncode,
        "stdout": result.stdout, "stderr": result.stderr,
        "fault_injection": {"reset_rng": reset_rng,
                            "fail_final_save": fail_final_save,
                            "fail_group4_pointer": fail_group4_pointer}})
    if expect_success:
        assert result.returncode == 0, result.stdout + "\n" + result.stderr
    else:
        assert result.returncode != 0, "Invalid resume unexpectedly succeeded"
    return result


def latest(output):
    pointer = read(output / "resume/LATEST.json")
    # The store owns the exact pointer field name; accept its explicitly
    # relative group directory but never infer state from a glob of weights.
    relative = pointer.get("directory", pointer.get("checkpoint", pointer.get("group_dir")))
    if relative is None:
        raise AssertionError(f"Unknown committed pointer schema: {pointer}")
    directory = output / "resume" / relative
    return directory, read(directory / "metadata.json"), torch.load(
        directory / "state.pt", map_location="cpu", weights_only=False)


def snapshot_tree(directory):
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in directory.rglob("*") if p.is_file()}


def reseal_synthetic_state(output, state, *, progress=None):
    """Make internally hash-consistent negative fixtures, never real artifacts."""
    directory, meta, _ = latest(output)
    payload = directory / "state.pt"
    torch.save(state, payload)
    meta["payload_bytes"] = payload.stat().st_size
    meta["payload_sha256"] = hashlib.sha256(payload.read_bytes()).hexdigest()
    if progress is not None:
        meta["progress"] = progress
    write_json(directory / "metadata.json", meta)
    pointer_path = output / "resume/LATEST.json"
    pointer = read(pointer_path)
    pointer["metadata_sha256"] = hashlib.sha256((directory / "metadata.json").read_bytes()).hexdigest()
    write_json(pointer_path, pointer)


def assert_exact(left, right):
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor) and left.dtype == right.dtype
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert isinstance(right, np.ndarray) and left.dtype == right.dtype
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert isinstance(right, dict) and left.keys() == right.keys()
        for key in left:
            assert_exact(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            assert_exact(a, b)
    else:
        assert left == right


def normalized_log(output):
    return [{k: v for k, v in row.items() if k not in {"group_seconds", "elapsed_seconds"}}
            for row in read_rows(output / "training_log.jsonl")]


def compare_outputs(full, resumed):
    assert read_rows(full / "rollouts.jsonl") == read_rows(resumed / "rollouts.jsonl")
    assert normalized_log(full) == normalized_log(resumed)
    _, _, first = latest(full)
    _, _, second = latest(resumed)
    for key in ("model", "optimizer", "rng", "scheduler", "initial_hash"):
        assert_exact(first[key], second[key])
    progress1 = {k: v for k, v in first["progress"].items() if k != "elapsed_seconds"}
    progress2 = {k: v for k, v in second["progress"].items() if k != "elapsed_seconds"}
    assert_exact(progress1, progress2)
    assert first["progress"]["completed_groups"] == 4
    assert first["progress"]["optimizer_steps"] == 2
    assert first["scheduler"] is None


@pytest.fixture(scope="module")
def acceptance(tmp_path_factory):
    work = tmp_path_factory.mktemp("phase_c_resume_synthetic")
    fixture_data(work)
    full, paused = work / "continuous", work / "paused"
    cli(work, full)
    cli(work, paused, "--stop-after-groups", "2")
    group2, meta2, state2 = latest(paused)
    assert state2["progress"]["completed_groups"] == 2
    assert state2["progress"]["optimizer_steps"] == 1
    # Every negative case starts from the exact same committed group-2 state.
    baseline = work / "baseline_group_2"
    shutil.copytree(paused, baseline)
    result = cli(work, paused, "--resume")
    return SimpleAcceptance(work, full, paused, baseline, result, meta2)


class SimpleAcceptance:
    def __init__(self, work, full, resumed, baseline, result, group2_meta):
        self.work, self.full, self.resumed, self.baseline = work, full, resumed, baseline
        self.result, self.group2_meta = result, group2_meta

    def copy(self, name):
        output = self.work / name
        shutil.copytree(self.baseline, output)
        return output


def test_same_cli_continuous_4_equals_clean_process_2_plus_2(acceptance):
    a = acceptance
    compare_outputs(a.full, a.resumed)
    rows = read_rows(a.resumed / "training_log.jsonl")
    assert [r["group_index"] for r in rows] == [0, 1, 2, 3]
    assert rows[1]["optimizer_step_executed"] is False
    assert rows[2]["optimizer_step_executed"] is True
    assert rows[2]["completed_groups"] == 3 and rows[2]["optimizer_steps"] == 2
    traces = read_rows(a.resumed / "rollouts.jsonl")
    assert len(traces) == 8 and all(t["source_mode"] == OUTPUT_MODE for t in traces)
    manifest = read(a.resumed / "manifest.json")
    assert manifest["source_mode"] == "SYNTHETIC_NO_PRETRAINED_MODEL_RESUME_ACCEPTANCE"


@pytest.mark.parametrize("changed", ["ordered_pairs", "ordered_corpus", "effective_config",
                                     "tokenizer_metadata"])
def test_stale_data_or_configuration_refused_before_model_load_or_write(acceptance, changed):
    a = acceptance
    output = a.copy("reject_" + changed)
    before = snapshot_tree(output)
    marker = a.work / ("load_marker_" + changed)
    paths = {"ordered_pairs": a.work / "data/pairs.jsonl",
             "ordered_corpus": a.work / "data/corpus.jsonl",
             "effective_config": a.work / "config.json",
             "tokenizer_metadata": a.work / "SYNTHETIC_NO_PRETRAINED_MODEL/tokenizer_config.json"}
    path = paths[changed]
    original = path.read_bytes()
    try:
        if changed in {"ordered_pairs", "ordered_corpus"}:
            # Sorting still produces the same schedule; source order must
            # nevertheless be part of the declared data fingerprint.
            path.write_text("\n".join(reversed(path.read_text().splitlines())) + "\n")
        elif changed == "effective_config":
            config = read(path)
            config["learning_rate"] *= 2
            write_json(path, config)
        else:
            value = read(path)
            value["note"] += " CHANGED"
            write_json(path, value)
        cli(a.work, output, "--resume", marker=marker, expect_success=False)
        assert not marker.exists()
        assert snapshot_tree(output) == before
    finally:
        path.write_bytes(original)


def test_uncommitted_append_tails_are_removed_before_resume(acceptance):
    a = acceptance
    output = a.copy("uncommitted_tail")
    for name in ("rollouts.jsonl", "training_log.jsonl"):
        with (output / name).open("ab") as handle:
            handle.write(b'{"UNCOMMITTED_TAIL":"partial')
    cli(a.work, output, "--resume")
    compare_outputs(a.full, output)
    assert all("UNCOMMITTED_TAIL" not in (output / name).read_text()
               for name in ("rollouts.jsonl", "training_log.jsonl"))


@pytest.mark.parametrize("damage", ["missing_prefix", "changed_prefix"])
def test_committed_log_prefix_loss_or_mutation_refuses_without_writes(acceptance, damage):
    a = acceptance
    output = a.copy(damage)
    path = output / "training_log.jsonl"
    data = path.read_bytes()
    path.write_bytes(data[:-10] if damage == "missing_prefix" else bytes([data[0] ^ 1]) + data[1:])
    # A valid first log's uncommitted tail must not be truncated when any
    # other committed prefix is missing or damaged.
    with (output / "rollouts.jsonl").open("ab") as handle:
        handle.write(b'{"UNCOMMITTED_TAIL":"must remain on rejection')
    before = snapshot_tree(output)
    marker = a.work / ("load_marker_" + damage)
    cli(a.work, output, "--resume", marker=marker, expect_success=False)
    assert not marker.exists() and snapshot_tree(output) == before


def test_weights_only_is_not_a_resumable_checkpoint(acceptance):
    a = acceptance
    output = a.copy("weights_only")
    directory, _, state = latest(output)
    # Hashes are kept internally consistent, so this must fail on the missing
    # optimizer/RNG/progress schema, not merely payload integrity.
    reseal_synthetic_state(output, state["model"])
    before = snapshot_tree(output)
    marker = a.work / "load_marker_weights_only"
    result = cli(a.work, output, "--resume", marker=marker, expect_success=False)
    assert "weight-only" in result.stderr or "Incomplete checkpoint" in result.stderr
    assert not marker.exists() and snapshot_tree(output) == before


@pytest.mark.parametrize("damage", ["next_group_offset", "missing_rng"])
def test_semantic_resume_state_faults_rejected_even_with_valid_hashes(acceptance, damage):
    a = acceptance
    output = a.copy("semantic_" + damage)
    _, _, state = latest(output)
    if damage == "next_group_offset":
        state["progress"]["next_group"]["group_index"] += 1
        reseal_synthetic_state(output, state, progress=state["progress"])
    else:
        del state["rng"]
        reseal_synthetic_state(output, state)
    before = snapshot_tree(output)
    marker = a.work / ("load_marker_semantic_" + damage)
    cli(a.work, output, "--resume", marker=marker, expect_success=False)
    assert not marker.exists() and snapshot_tree(output) == before


def test_comparison_detects_actual_clean_process_rng_reset(acceptance):
    a = acceptance
    output = a.copy("fault_injected_RNG_reset")
    cli(a.work, output, "--resume", reset_rng=True)
    good = read_rows(a.full / "rollouts.jsonl")
    bad = read_rows(output / "rollouts.jsonl")
    assert bad[4]["group_index"] == 2  # actual first resumed group, no cursor drift
    assert good[:4] == bad[:4]  # committed prefix preserved before injection
    assert good[4]["fixture_rng_draws"] != bad[4]["fixture_rng_draws"]
    with pytest.raises(AssertionError):
        compare_outputs(a.full, output)
    _, _, good_state = latest(a.full)
    _, _, bad_state = latest(output)
    with pytest.raises(AssertionError):
        assert_exact(good_state["rng"], bad_state["rng"])


def test_committed_final_group_can_finish_failed_export_without_new_rollouts(acceptance):
    a = acceptance
    output = a.work / "failed_final_export"
    result = cli(a.work, output, expect_success=False, fail_final_save=True)
    assert "INTENTIONAL_SYNTHETIC_FINAL_EXPORT_FAILURE" in result.stderr
    directory, _, state = latest(output)
    assert state["progress"]["completed_groups"] == 4
    assert state["progress"]["optimizer_steps"] == 2
    assert read(output / "manifest.json")["status"] == "failed"
    committed_state = snapshot_tree(output / "resume")
    logs_before = {name: (output / name).read_bytes()
                   for name in ("rollouts.jsonl", "training_log.jsonl")}
    cli(a.work, output, "--resume")
    assert read(output / "manifest.json")["status"] == "completed"
    assert snapshot_tree(output / "resume") == committed_state
    assert {name: (output / name).read_bytes() for name in logs_before} == logs_before
    compare_outputs(a.full, output)
    before = snapshot_tree(output)
    marker = a.work / "load_marker_already_completed"
    cli(a.work, output, "--resume", marker=marker, expect_success=False)
    assert not marker.exists() and snapshot_tree(output) == before


def test_failed_pointer_commit_retains_orphan_and_resumes_previous_commit(acceptance):
    a = acceptance
    output = a.work / "failed_pointer_commit"
    result = cli(a.work, output, expect_success=False, fail_group4_pointer=True)
    assert "INTENTIONAL_SYNTHETIC_GROUP4_POINTER_COMMIT_FAILURE" in result.stderr
    directory2, _, state2 = latest(output)
    assert state2["progress"]["completed_groups"] == 2
    assert len(read_rows(output / "training_log.jsonl")) == 4  # uncommitted tail
    orphans = [p for p in (output / "resume").glob("group_000004*") if p.is_dir()]
    assert len(orphans) == 1
    orphan = orphans[0]
    orphan_bytes = snapshot_tree(orphan)
    cli(a.work, output, "--resume")
    directory4, _, state4 = latest(output)
    assert state4["progress"]["completed_groups"] == 4
    assert state4["progress"]["optimizer_steps"] == 2
    assert directory4 != orphan and directory4 != directory2
    assert snapshot_tree(orphan) == orphan_bytes  # retained, never overwritten
    compare_outputs(a.full, output)
