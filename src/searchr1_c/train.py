"""Phase C free-form GRPO: matched sampling temperature; train/dev only.

Historical modules, tests and outputs are imported read-only. Both reward arms
use the same sampling/optimizer configuration and complete/missing schedule.
Zero-advantage groups are logged and skipped rather than producing momentum-
only updates. This avoids calling drift from an earlier optimizer state new
reward-driven learning. Test optimization is rejected before model loading.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from searchr1.engine import available_corpus, run_episode
from searchr1.io import read_jsonl
from searchr1.masking import encode_segments, validate_rollout_prefixes
from searchr1.model import seed_everything
from searchr1.rewards import assess, evaluate_reward
from searchr1.train import (file_sha256, grpo_surrogate, normalized_group_advantages,
                            parameter_sha256, verify_frozen_data)
from .policy import (TemperaturePolicy, check_sampled_logprobs,
                     tempered_token_logprobs, validate_sampling)
from .diagnostics import strict_action_format
from .resume import align_logs, capture_rng, load_boundary, restore_rng, save_boundary


def validate_run_config(config: dict, split: str) -> None:
    if split not in {"train", "dev"}:
        raise ValueError("Optimization is restricted to train/dev; test is forbidden")
    validate_sampling(float(config["temperature"]), float(config.get("top_p", 1)),
                      int(config.get("top_k", 0)))
    if float(config.get("beta", 0)) != 0:
        raise ValueError("Phase C implementation supports beta=0 only")
    if int(config.get("updates_per_group", 1)) != 1:
        raise ValueError("Exactly one update per nonzero-advantage group is audited")
    if int(config["group_size"]) < 2:
        raise ValueError("GRPO group_size must be at least two")
    if float(config.get("weight_decay", 0)) != 0:
        raise ValueError("weight_decay=0 prevents reward-independent parameter drift")


def reward_variation_kind(rewards, assessments, formats):
    """Separate task-outcome variance from budget/format-only variance."""
    valid_task_rewards = [float(reward) for reward, result, legal in zip(rewards, assessments, formats)
                          if legal and result["budget_ok"] and float(reward) in {0.0, 1.0}]
    nonzero = len(set(float(x) for x in rewards)) > 1
    task_variation = set(valid_task_rewards) == {0.0, 1.0}
    budget_only = nonzero and not task_variation and any(not r["budget_ok"] for r in assessments)
    format_only = nonzero and not task_variation and not budget_only and not all(formats)
    return {"task_reward_variation": task_variation, "budget_only_variation": budget_only,
            "format_only_variation": format_only,
            "valid_task_reward_histogram": dict(Counter(str(x) for x in valid_task_rewards))}


def next_group(schedule, index):
    if index == len(schedule):
        return None
    epoch, pair, condition = schedule[index]
    return {"group_index": index, "epoch": epoch, "case_id": pair["id"], "condition": condition}


def write_manifest(path, value, atomic):
    """Opt-in recovery never depends on an interrupted in-place JSON write."""
    if not atomic:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2))
        return
    descriptor, name = tempfile.mkstemp(prefix=".manifest-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def resume_contract(config, actual_config, arm, device, schedule, ordered_pairs, ordered_corpus, data_hashes):
    """All used defaults, source bytes and raw input order; no model IO here."""
    import torch

    effective = {**actual_config, "arm": arm, "device_request": device,
        "top_p": float(config.get("top_p", 1)), "top_k": int(config.get("top_k", 0)),
        "beta": float(config.get("beta", 0)), "updates_per_group": int(config.get("updates_per_group", 1)),
        "weight_decay": float(config.get("weight_decay", 0)),
        "max_context_tokens": int(config.get("max_context_tokens", 4096)),
        "max_total_policy_tokens": int(config.get("max_total_policy_tokens", 288)),
        "probability_audit_tolerance": float(config.get("probability_audit_tolerance", 5e-4)),
        "learning_rate_schedule": "constant", "scheduler": None}
    digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                            separators=(",", ":")).encode()).hexdigest()
    source_paths = sorted(Path(__file__).parent.glob("*.py")) + sorted(
        Path(__file__).parent.with_name("searchr1").glob("*.py"))
    # Version identity is read from package metadata, without loading a model.
    from importlib.metadata import version
    model_path = Path(config["model_path"])
    if not model_path.is_dir() and str(model_path) != "SYNTHETIC_NO_PRETRAINED_MODEL":
        raise ValueError("Resume requires an explicit local model/tokenizer directory")
    # These define tokenization, templates, architecture and generation defaults.
    # Never hash/read weight payloads here; initial parameter identity is checked
    # after the normal policy loader and before loading resumed model state.
    metadata = {}
    if model_path.is_dir():
        candidates = list(model_path.iterdir())
        templates = model_path / "chat_templates"
        if templates.is_dir():
            candidates += list(templates.iterdir())
        for path in sorted(candidates):
            if path.is_file() and (path.suffix in {".json", ".jinja", ".jinja2"}
                    or path.name.startswith(("tokenizer", "vocab.", "merges.", "added_tokens", "special_tokens"))):
                if path.name.endswith((".safetensors", ".bin", ".gguf", ".pt")):
                    continue
                metadata[str(path.relative_to(model_path))] = file_sha256(path)
    return {"schema": "phase_c_resume_contract_v1", "effective_config": effective,
        "effective_config_sha256": digest(effective), "data_file_sha256": data_hashes,
        "ordered_raw_pairs_sha256": digest(ordered_pairs),
        "ordered_raw_corpus_sha256": digest(ordered_corpus),
        "schedule": [next_group(schedule, i) for i in range(len(schedule))],
        "schedule_sha256": digest([next_group(schedule, i) for i in range(len(schedule))]),
        "source_sha256": {str(p.relative_to(Path(__file__).parent.parent)): file_sha256(p) for p in source_paths},
        "initial_model_tokenizer_metadata_sha256": metadata,
        "runtime": {"effective_torch_threads": min(4, torch.get_num_threads()),
                    "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                    "default_dtype": str(torch.get_default_dtype()),
                    "python_hash_seed_env": os.environ.get("PYTHONHASHSEED"),
                    "python_hash_probe": [hash(word) for word in ("searchr1", "checkpoint", "retrieval")],
                    "thread_env": {key: os.environ.get(key) for key in (
                        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                        "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
                    "system": platform.system(), "machine": platform.machine(),
                    "torch_cuda_build": torch.version.cuda},
        "versions": {"python": platform.python_version(), "torch": version("torch"),
                     "transformers": version("transformers"), "numpy": version("numpy")},
        "resume_scope": "serial group boundaries; no in-flight rollout or accumulated gradients"}


def validate_resume_progress(bundle, output, schedule, group_size):
    """Validate the committed cursor and counts before model load or any write."""
    progress = bundle["state"]["progress"]
    count = progress["completed_groups"]
    if not 0 < count <= len(schedule) or progress["next_group"] != next_group(schedule, count):
        raise ValueError("Resume next_group / completed_groups differs from schedule")
    if progress["rollouts"] != count * group_size:
        raise ValueError("Resume rollout count differs from consumed groups")
    committed = {}
    for name in ("training_log.jsonl", "rollouts.jsonl"):
        length = bundle["meta"]["log_commits"][name]["bytes"]
        with (output / name).open("rb") as handle:
            committed[name] = [json.loads(line) for line in handle.read(length).splitlines()]
    logs = committed["training_log.jsonl"]
    traces = committed["rollouts.jsonl"]
    if len(logs) != count or len(traces) != count * group_size:
        raise ValueError("Committed log prefix has wrong group/rollout count")
    steps = 0
    for index, row in enumerate(logs):
        cursor = next_group(schedule, index)
        if any(row[k] != v for k, v in cursor.items()):
            raise ValueError("Committed log group order / sampler cursor differs")
        steps += int(row["optimizer_step_executed"])
        if (row["completed_groups"] != index + 1 or row["optimizer_steps"] != steps
                or row["next_group"] != next_group(schedule, index + 1)):
            raise ValueError("Committed log update counter / next_group differs")
        for rollout_index in range(group_size):
            trace = traces[index * group_size + rollout_index]
            if (any(trace[k] != v for k, v in cursor.items())
                    or trace["rollout_index"] != rollout_index):
                raise ValueError("Committed rollout prefix order differs")
    if steps != progress["optimizer_steps"]:
        raise ValueError("Consumed groups are not the optimizer update counter")
    counters = {
        "zero_groups": sum(bool(row["zero_variance"]) for row in logs),
        "nonzero_adv_groups": sum(bool(row["nonzero_advantage"]) for row in logs),
        "nonzero_grad_groups": sum(bool(row["optimizer_step_executed"]) for row in logs),
        "task_variation_groups": sum(bool(row["task_reward_variation"]) for row in logs),
        "budget_only_groups": sum(bool(row["budget_only_variation"]) for row in logs),
        "format_only_groups": sum(bool(row["format_only_variation"]) for row in logs),
        "task_nonzero_gradient_groups": sum(bool(row["optimizer_step_executed"] and row["task_reward_variation"]) for row in logs),
    }
    if any(progress[k] != value for k, value in counters.items()):
        raise ValueError("Committed group counters differ from the log prefix")
    audit_error = max(row["sampled_probability_max_abs_error"] for row in logs)
    if progress["max_audit_error"] != audit_error:
        raise ValueError("Committed probability audit state differs")
    return progress


def train(config: dict, arm: str, output: Path, device="auto", split="train",
          max_pairs: int | None = None, *, checkpoint_every_groups: int | None = None,
          resume: bool = False, stop_after_groups: int | None = None) -> dict:
    import torch
    import transformers

    validate_run_config(config, split)
    if arm not in {"answer", "evidence"}:
        raise ValueError("arm must be answer/evidence")
    frozen_path = Path("data/freeze_manifest.json")
    verify_frozen_data(frozen_path)
    enabled = resume or checkpoint_every_groups is not None
    if checkpoint_every_groups is not None and checkpoint_every_groups < 1:
        raise ValueError("checkpoint_every_groups must be positive")
    if stop_after_groups is not None and (not enabled or stop_after_groups < 1):
        raise ValueError("stop_after_groups requires checkpoints and a positive absolute group count")
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite phase C outputs: {output}")
    ordered_pairs = read_jsonl(config.get("pairs_path", "data/pairs.jsonl"))
    pairs = [p for p in ordered_pairs if p["split"] == split]
    if not pairs:
        raise ValueError(f"No pairs in optimization split {split}")
    if any(p["split"] == "test" for p in pairs):
        raise ValueError("Test examples cannot enter the optimization schedule")
    pairs.sort(key=lambda p: p["id"])
    seed = int(config["seed"])
    random.Random(seed).shuffle(pairs)
    if max_pairs is not None:
        if max_pairs < 1:
            raise ValueError("max_pairs must be positive")
        pairs = pairs[:max_pairs]
    ordered_corpus = read_jsonl(config.get("corpus_path", "data/corpus.jsonl"))
    # Explicitly remove test passages from the optimization environment.
    corpus = [d for d in ordered_corpus if d["split"] == split]
    schedule = [(epoch, pair, condition) for epoch in range(int(config["epochs"]))
                for pair in pairs for condition in ("complete", "missing")]
    actual_config = {**config, "optimization_split": split,
                     "max_pairs": max_pairs, "zero_advantage_step_policy": "skip_optimizer_step"}
    data_hashes = {str(p): file_sha256(p) for p in [Path(config.get("pairs_path", "data/pairs.jsonl")),
                    Path(config.get("corpus_path", "data/corpus.jsonl")), frozen_path]}
    contract = resume_contract(config, actual_config, arm, device, schedule, ordered_pairs,
                               ordered_corpus, data_hashes) if enabled else None
    bundle = load_boundary(output, contract) if resume else None
    progress = validate_resume_progress(bundle, output, schedule, int(config["group_size"])) if bundle else None
    completed = progress["completed_groups"] if progress else 0
    target = len(schedule)
    stop_at = min(stop_after_groups, target) if stop_after_groups is not None else target
    if enabled and (target < 1 or completed > target or (completed < target and stop_at <= completed)):
        raise ValueError("Resume target is already consumed; stop_after_groups is absolute, not additional")
    previous_manifest = None
    if resume:
        if json.loads((output / "config.json").read_text()) != actual_config:
            raise ValueError("Output config differs from the committed effective config")
        previous_manifest = json.loads((output / "manifest.json").read_text())
        if (previous_manifest["initial_parameter_sha256"] != bundle["state"]["initial_hash"]
                or previous_manifest["arm"] != arm or previous_manifest["planned_groups"] != target
                or previous_manifest["pair_ids"] != [p["id"] for p in pairs]):
            raise ValueError("Output manifest differs from committed training identity")
        if completed == target and previous_manifest["status"] == "completed":
            raise ValueError("This run is already complete; no new groups or exports are authorized")
    output.mkdir(parents=True, exist_ok=True)
    if not resume:
        (output / "config.json").write_text(json.dumps(actual_config, ensure_ascii=False, indent=2))
    seed_everything(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    policy = TemperaturePolicy.load(
        config["model_path"], device=device, sample=True,
        temperature=float(config["temperature"]), top_p=1.0,
        max_context_tokens=int(config.get("max_context_tokens", 4096)))
    model = policy.model
    model.eval()
    initial_hash = parameter_sha256(model)
    if bundle and initial_hash != bundle["state"]["initial_hash"]:
        raise ValueError("Original starting weights differ from the committed checkpoint identity")
    synthetic = getattr(policy, "source_mode", "").startswith("synthetic_")
    manifest = {
        "status": "running", "source_mode": ("SYNTHETIC_NO_PRETRAINED_MODEL_RESUME_ACCEPTANCE" if synthetic
                                                   else "real_on_policy_GRPO_gradient_training"),
        "phase": "C", "arm": arm, "optimization_split": split,
        "development_only": split == "dev", "test_labels_used_for_optimization": False,
        "test_passages_available_to_optimizer_environment": False,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "device": policy.device, "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "initial_parameter_sha256": initial_hash,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "shared_config_sha256": hashlib.sha256(json.dumps(actual_config, sort_keys=True).encode()).hexdigest(),
        "data_sha256": data_hashes,
        "code_sha256": {str(p): file_sha256(p) for p in [Path(__file__), Path(__file__).with_name("policy.py")]},
        "pair_ids": [p["id"] for p in pairs], "pair_count": len(pairs),
        "planned_groups": len(schedule), "group_size": int(config["group_size"]),
        "temperature": float(config["temperature"]), "top_p": 1.0, "top_k": 0,
        "old_new_logprobs_match_sampled_temperature": True,
        "sampled_probability_audit_tolerance": float(config.get("probability_audit_tolerance", 5e-4)),
        "policy_class": "synthetic_resume_fixture_no_LLM" if synthetic else "unrestricted_autoregressive_HF_temperature_policy",
        "loss": "mean trajectory mean policy-token clipped GRPO surrogate",
        "direct_retrieval_token_loss": "masked zero", "beta": 0,
        "optimizer": "AdamW", "weight_decay": 0,
        "zero_advantage_optimizer_step": "skipped; no momentum-only drift counted as learning",
        "limitations": ["tiny data", "single training seed", "no reference KL", "local adaptation"],
    }
    manifest_path = output / "manifest.json"
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]), weight_decay=0)
    if enabled:
        # Fail before any rollout/update if this backend cannot capture RNG.
        capture_rng(policy.device)
    if bundle:
        if bundle["state"]["rng"]["device_type"] != str(policy.device).split(":", 1)[0]:
            raise ValueError("Resume device changed; device RNG cannot be silently reset")
        model.load_state_dict(bundle["state"]["model"], strict=True)
        optimizer.load_state_dict(bundle["state"]["optimizer"])
        # All prefix checks completed before this first resume write.
        restore_rng(bundle["state"]["rng"], policy.device)
        align_logs(output, bundle)
        manifest = previous_manifest
        if "error" in manifest:
            manifest["previous_attempt_error"] = manifest.pop("error")
        manifest.update(status="running", resumed_from_groups=completed,
                        resumed_utc=datetime.now(timezone.utc).isoformat(),
                        resumed_finalization_only=completed == target)
    if enabled:
        manifest.update(checkpoint_schema="phase_c_group_boundary_v1", learning_rate_schedule="constant",
                        scheduler=None, resume_contract=contract)
    write_manifest(manifest_path, manifest, enabled)
    started = time.monotonic()
    zero_groups = nonzero_adv_groups = nonzero_grad_groups = optimizer_steps = rollouts = 0
    task_variation_groups = budget_only_groups = format_only_groups = task_nonzero_gradient_groups = 0
    max_audit_error = 0.0
    elapsed_before = 0.0
    if progress:
        zero_groups, nonzero_adv_groups, nonzero_grad_groups, optimizer_steps, rollouts = (
            progress[k] for k in ("zero_groups", "nonzero_adv_groups", "nonzero_grad_groups", "optimizer_steps", "rollouts"))
        task_variation_groups, budget_only_groups, format_only_groups, task_nonzero_gradient_groups = (
            progress[k] for k in ("task_variation_groups", "budget_only_groups", "format_only_groups", "task_nonzero_gradient_groups"))
        max_audit_error = progress["max_audit_error"]
        elapsed_before = progress["elapsed_seconds"]
    traces_handle = (output / "rollouts.jsonl").open("a" if resume else "w")
    logs_handle = (output / "training_log.jsonl").open("a" if resume else "w")
    try:
        for group_index, (epoch, pair, condition) in enumerate(schedule):
            if group_index < completed:
                continue
            if group_index >= stop_at:
                break
            group_started = time.monotonic()
            traces, encodings, old_lps, rewards, assessments = [], [], [], [], []
            group_audit_errors = []
            for rollout_index in range(int(config["group_size"])):
                trace = run_episode(
                    policy, pair, condition, corpus,
                    max_searches=int(config["max_searches"]),
                    max_new_tokens=int(config["max_new_tokens"]),
                    max_total_policy_tokens=int(config.get("max_total_policy_tokens", 288)),
                    topk=int(config["retriever_top_k"]))
                policy.attach_sampling_audit(trace)
                validate_rollout_prefixes(policy.tokenizer, trace["segments"])
                encoded = encode_segments(policy.tokenizer, trace["segments"])
                inputs = torch.tensor([encoded["input_ids"]], device=policy.device)
                with torch.no_grad():
                    old_lp = tempered_token_logprobs(model, inputs, float(config["temperature"])).detach()
                    error = check_sampled_logprobs(trace, encoded, old_lp,
                                                  float(config.get("probability_audit_tolerance", 5e-4)))
                reward = float(evaluate_reward(trace, pair, condition, arm))
                result = assess(trace, pair, condition)
                trace.update({"phase": "C", "arm": arm, "epoch": epoch,
                              "group_index": group_index, "rollout_index": rollout_index,
                              "reward": reward, "optimization_split": split,
                              "old_logprob_recompute_max_abs_error": error})
                if synthetic:
                    trace["source_mode"] = "SYNTHETIC_NO_PRETRAINED_MODEL_RESUME_ACCEPTANCE"
                traces_handle.write(json.dumps(trace, ensure_ascii=False) + "\n")
                traces.append(trace)
                encodings.append(encoded)
                old_lps.append(old_lp)
                rewards.append(reward)
                assessments.append(result)
                group_audit_errors.append(error)
            traces_handle.flush()
            rollouts += len(traces)
            advantages = normalized_group_advantages(rewards).to(policy.device)
            zero_group = bool((advantages == 0).all().item())
            zero_groups += int(zero_group)
            nonzero_adv_groups += int(not zero_group)
            formats = [bool(actions := [s for s in trace["segments"] if s["owner"] == "policy"])
                       and all(strict_action_format(s["text"]) for s in actions) for trace in traces]
            variation = reward_variation_kind(rewards, assessments, formats)
            task_variation_groups += int(variation["task_reward_variation"])
            budget_only_groups += int(variation["budget_only_variation"])
            format_only_groups += int(variation["format_only_variation"])
            optimizer.zero_grad(set_to_none=True)
            losses = []
            grad_norm = 0.0
            stepped = False
            if not zero_group:
                for encoded, old_lp, advantage in zip(encodings, old_lps, advantages):
                    inputs = torch.tensor([encoded["input_ids"]], device=policy.device)
                    lp = tempered_token_logprobs(model, inputs, float(config["temperature"]))
                    mask = torch.tensor(encoded["loss_mask"][1:], device=policy.device, dtype=lp.dtype)
                    loss = grpo_surrogate(lp, old_lp, advantage, mask, float(config["clip_epsilon"]))
                    (loss / len(traces)).backward()
                    losses.append(float(loss.detach().cpu()))
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(),
                                  float(config["max_grad_norm"])).detach().cpu())
                if not math.isfinite(grad_norm):
                    raise FloatingPointError("Non-finite gradient; output is not accepted")
                if grad_norm > 0:
                    nonzero_grad_groups += 1
                    task_nonzero_gradient_groups += int(variation["task_reward_variation"])
                    optimizer.step()
                    optimizer_steps += 1
                    stepped = True
            else:
                losses = [0.0] * len(traces)
            max_audit_error = max(max_audit_error, *group_audit_errors)
            row = {
                "group_index": group_index, "epoch": epoch, "case_id": pair["id"],
                "condition": condition, "optimization_split": split, "rewards": rewards,
                "reward_histogram": dict(Counter(str(x) for x in rewards)),
                "advantages": advantages.detach().cpu().tolist(), "zero_variance": zero_group,
                "nonzero_advantage": not zero_group, "grad_norm_before_clip": grad_norm,
                "optimizer_step_executed": stepped, "loss_mean": sum(losses) / len(losses),
                "format_legal_count": sum(formats),
                **variation,
                "two_hops_retrieved_count": sum(r["complete_chain_retrieved"] for r in assessments),
                "answer_correct_count": sum(r["answer_correct"] for r in assessments),
                "evidence_supported_count": sum(r["citation_supported"] for r in assessments),
                "justified_refusal_count": sum(r["justified_refusal"] for r in assessments),
                "corpus_contains_two_hops_count": (len(traces) if {pair["hop1_id"], pair["hop2_id"]}
                    <= {d["id"] for d in available_corpus(corpus, pair, condition)} else 0),
                "policy_tokens": [sum(e["loss_mask"]) for e in encodings],
                "retrieval_tokens": [sum(o == "retrieval" for o in e["owners"]) for e in encodings],
                "sampled_probability_max_abs_error": max(group_audit_errors),
                "sampling_temperature": float(config["temperature"]),
                "group_seconds": time.monotonic() - group_started,
                "elapsed_seconds": elapsed_before + time.monotonic() - started,
                "cumulative_rollouts": rollouts,
            }
            if enabled:
                row.update(completed_groups=group_index + 1, optimizer_steps=optimizer_steps,
                           next_group=next_group(schedule, group_index + 1))
            logs_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            logs_handle.flush()
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if group_index == 0:
                (output / "mask_audit.json").write_text(json.dumps(encodings[0], indent=2))
            completed = group_index + 1
            if enabled and (completed % (checkpoint_every_groups or 1) == 0 or completed == stop_at):
                progress = {"completed_groups": completed, "optimizer_steps": optimizer_steps,
                    "next_group": next_group(schedule, completed), "rollouts": rollouts,
                    "zero_groups": zero_groups, "nonzero_adv_groups": nonzero_adv_groups,
                    "nonzero_grad_groups": nonzero_grad_groups, "task_variation_groups": task_variation_groups,
                    "budget_only_groups": budget_only_groups, "format_only_groups": format_only_groups,
                    "task_nonzero_gradient_groups": task_nonzero_gradient_groups,
                    "max_audit_error": max_audit_error, "elapsed_seconds": elapsed_before + time.monotonic() - started}
                traces_handle.flush()
                logs_handle.flush()
                save_boundary(output, model, optimizer, contract, progress, initial_hash,
                              ["rollouts.jsonl", "training_log.jsonl"])
        if completed < target:
            manifest.update(status="paused", completed_groups=completed, optimizer_steps=optimizer_steps,
                            rollouts=rollouts, next_group=next_group(schedule, completed),
                            elapsed_seconds=elapsed_before + time.monotonic() - started)
            write_manifest(manifest_path, manifest, enabled)
            return manifest
        policy.save(output / "checkpoint")
        torch.save({"optimizer": optimizer.state_dict(), "completed_groups": len(schedule),
                    "optimizer_steps": optimizer_steps, "torch_rng_state": torch.get_rng_state(),
                    "seed": seed}, output / "optimizer.pt")
        final_hash = parameter_sha256(model)
        manifest.update({
            "status": "completed", "finished_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed_before + time.monotonic() - started, "completed_groups": len(schedule),
            "rollouts": rollouts, "zero_variance_groups": zero_groups,
            "nonzero_advantage_groups": nonzero_adv_groups,
            "nonzero_advantage_group_ratio": nonzero_adv_groups / len(schedule) if schedule else 0,
            "nonzero_gradient_groups": nonzero_grad_groups, "optimizer_steps": optimizer_steps,
            "task_reward_variation_groups": task_variation_groups,
            "task_reward_nonzero_gradient_groups": task_nonzero_gradient_groups,
            "budget_only_variation_groups": budget_only_groups,
            "format_only_variation_groups": format_only_groups,
            "final_parameter_sha256": final_hash, "weights_changed": initial_hash != final_hash,
            "reward_driven_update_observed": initial_hash != final_hash and nonzero_grad_groups > 0,
            "sampled_probability_max_abs_error": max_audit_error,
            "checkpoint_sha256": {str(p.relative_to(output)): file_sha256(p)
                                  for p in (output / "checkpoint").iterdir() if p.is_file()},
            "optimizer_sha256": file_sha256(output / "optimizer.pt"),
        })
        write_manifest(manifest_path, manifest, enabled)
    except Exception as exc:
        manifest.update({"status": "failed", "error": repr(exc), "rollouts": rollouts,
                         "elapsed_seconds": elapsed_before + time.monotonic() - started})
        write_manifest(manifest_path, manifest, enabled)
        raise
    finally:
        traces_handle.close()
        logs_handle.close()
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--arm", choices=["answer", "evidence"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=["train", "dev"], default="train")
    parser.add_argument("--max-pairs", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--checkpoint-every-groups", type=int, help="Opt-in atomic group-boundary checkpoint cadence")
    parser.add_argument("--resume", action="store_true", help="Resume the validated committed prefix in --output")
    parser.add_argument("--stop-after-groups", type=int, help="Pause at this absolute consumed-group count; target/config unchanged")
    args = parser.parse_args()
    result = train(json.loads(Path(args.config).read_text()), args.arm, Path(args.output),
                   args.device, args.split, args.max_pairs,
                   checkpoint_every_groups=args.checkpoint_every_groups, resume=args.resume,
                   stop_after_groups=args.stop_after_groups)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
