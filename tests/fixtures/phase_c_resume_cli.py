"""Clean-process adapter for the *real* Phase C CLI, with synthetic boundaries.

No pretrained model, tokenizer, LLM generation, data download, or alternate
training loop is present. The six-by-eight positional tensor is the same kind
of mathematical fixture used in test_phase_c_temperature.py. It exercises the
existing loop, masking/audit, GRPO surrogate, AdamW, and checkpoint/resume code.
Every output must retain the explicit synthetic source label.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import runpy
from types import SimpleNamespace

import numpy as np
import torch

import searchr1.engine as engine
import searchr1.rewards as rewards
import searchr1.train as original_train
import searchr1_c.resume as resume_store
from searchr1.masking import encode_segments
from searchr1_c.policy import TemperaturePolicy


torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)


class TinyTensor(torch.nn.Module):
    """48 scalar logits, not a language model or loaded model weights."""

    def __init__(self):
        super().__init__()
        self.position_logits = torch.nn.Parameter(
            torch.arange(48, dtype=torch.float32).reshape(6, 8) / 100)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(
            logits=self.position_logits[:input_ids.shape[1]].unsqueeze(0))


class TinyTokenizer:
    bos_token_id = 0
    eos_token_id = 7
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [1]


class TinyPolicy(TemperaturePolicy):
    source_mode = "synthetic_resume_fixture_no_LLM"

    def save(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        if os.environ.get("FIXTURE_FAIL_FINAL_SAVE") == "1":
            (path / "INTENTIONAL_FIXTURE_EXPORT_FAILURE.txt").write_text(
                "Synthetic final-export failure after boundary commit; no LLM involved.\n")
            raise RuntimeError("INTENTIONAL_SYNTHETIC_FINAL_EXPORT_FAILURE")
        torch.save(self.model.state_dict(), path / "synthetic_tensor.pt")
        (path / "SOURCE_MODE.json").write_text(json.dumps({
            "source_mode": self.source_mode,
            "pretrained_model_loaded": False,
            "LLM_training_or_inference": False,
        }))


def load_fixture(cls, path, device="auto", **kwargs):
    if device != "cpu":
        raise ValueError("Synthetic resume fixture is CPU-only")
    if path != "SYNTHETIC_NO_PRETRAINED_MODEL":
        raise ValueError("Synthetic wrapper must never read model weights")
    marker = os.environ.get("FIXTURE_POLICY_LOAD_SENTINEL")
    if marker:
        with Path(marker).open("a") as handle:
            handle.write("SYNTHETIC_TENSOR_INITIALIZED\n")
    # Initialization deliberately consumes all relevant global RNGs. A resume
    # that restores RNG *before* policy construction will fail the comparison.
    random.random()
    np.random.random(3)
    torch.rand(5)
    return TinyPolicy(TinyTensor(), TinyTokenizer(), "cpu", **kwargs)


episode_counts = {}


def synthetic_episode(policy, pair, condition, corpus, **kwargs):
    key = (pair["id"], condition)
    member = episode_counts.get(key, 0)
    episode_counts[key] = member + 1
    if member not in (0, 1):
        raise ValueError("Fixture has exactly two members per unique group")
    # Different causal positions prevent the two complete-side gradients from
    # cancelling even if the sampled token happens to be the same.
    segments = [
        {"owner": "prompt", "text": "synthetic context", "token_ids": [1] * (member + 1)},
        {"owner": "retrieval", "text": "synthetic evidence", "token_ids": [2]},
    ]
    prefix = encode_segments(policy.tokenizer, segments)["input_ids"]
    python_draw = random.random()
    numpy_draw = float(np.random.random())
    torch_draw = float(torch.rand(()))
    probabilities = (policy.model.position_logits[len(prefix) - 1].detach()
                     / policy.temperature).softmax(-1)
    token = int(torch.multinomial(probabilities, 1).item())
    sampled_lp = float(probabilities[token].log())
    text = "<answer>synthetic answer</answer><cite>fixture_h1,fixture_h2</cite>"
    audit = {"token_ids": [token], "prefix_token_ids": prefix,
             "sampled_token_logprobs": [sampled_lp],
             "sampling_temperature": policy.temperature, "top_p": 1.0, "top_k": 0}
    policy._sampling_audits.append(audit)
    segments.append({"owner": "policy", "text": text,
                     "token_ids": [token], "prefix_token_ids": prefix})
    return {
        "source_mode": policy.source_mode,
        "case_id": pair["id"], "split": pair["split"],
        "question": pair["question"], "condition": condition,
        "family": pair["family"], "segments": segments, "events": [],
        "termination": "answer", "final_response": text, "search_count": 0,
        "policy_token_count": 1, "budget_exceeded": False,
        "fixture_member": member,
        "fixture_rng_draws": {"python": python_draw, "numpy": numpy_draw,
                              "torch": torch_draw},
    }


def synthetic_assessment(trace, pair, condition):
    correct = condition == "complete" and trace["fixture_member"] == 1
    return {"budget_ok": True, "complete_chain_retrieved": condition == "complete",
            "answer_correct": correct, "citation_supported": correct,
            "justified_refusal": False}


def synthetic_reward(trace, pair, condition, arm):
    return float(synthetic_assessment(trace, pair, condition)["answer_correct"])


def synthetic_freeze_check(path):
    value = json.loads(Path(path).read_text())
    if value.get("source_mode") != "synthetic_resume_fixture_no_LLM":
        raise ValueError("This wrapper can only use isolated synthetic fixture data")
    return value


TemperaturePolicy.load = classmethod(load_fixture)
engine.run_episode = synthetic_episode
rewards.assess = synthetic_assessment
rewards.evaluate_reward = synthetic_reward
original_train.verify_frozen_data = synthetic_freeze_check

if os.environ.get("FIXTURE_RESET_RNG_ON_RESUME") == "1":
    original_restore = resume_store.restore_rng

    def intentionally_broken_restore(value, device):
        original_restore(value, device)
        # Fault injection exists only in this synthetic subprocess adapter.
        # It simulates a trainer that calls seed_everything after restoration.
        random.seed(271828)
        np.random.seed(271828)
        torch.manual_seed(271828)

    resume_store.restore_rng = intentionally_broken_restore

if os.environ.get("FIXTURE_FAIL_GROUP4_POINTER") == "1":
    original_replace = resume_store.os.replace
    pointer_failure_triggered = False

    def fail_group4_pointer_once(source, destination):
        global pointer_failure_triggered
        if (not pointer_failure_triggered and Path(destination).name == "LATEST.json"
                and json.loads(Path(source).read_text())["checkpoint"].startswith("group_000004")):
            pointer_failure_triggered = True
            raise OSError("INTENTIONAL_SYNTHETIC_GROUP4_POINTER_COMMIT_FAILURE")
        return original_replace(source, destination)

    resume_store.os.replace = fail_group4_pointer_once

# The implementation under test parses its own normal CLI and owns all
# iteration, optimization, checkpoint serialization, and restore operations.
runpy.run_module("searchr1_c.train", run_name="__main__")
