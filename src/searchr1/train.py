"""Small, auditable on-policy GRPO training with retrieved-token masking.

The implementation uses full-parameter float32 updates and beta=0, so there is
no reference-KL term. Rollouts are generated anew by the current policy. This
is a local pedagogical adaptation, not a reproduction of veRL performance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from .masking import encode_segments, validate_rollout_prefixes


def normalized_group_advantages(rewards, epsilon: float = 1e-8):
    import torch

    values = torch.as_tensor(rewards, dtype=torch.float32)
    std = values.std(unbiased=False)
    if std.item() <= epsilon:
        return torch.zeros_like(values)
    return (values - values.mean()) / (std + epsilon)


def grpo_surrogate(logprobs, old_logprobs, advantage, mask,
                   clip_epsilon: float = 0.2):
    """Token-level clipped surrogate, normalized over policy tokens only."""
    import torch

    mask = mask.to(logprobs.dtype)
    ratio = torch.exp(logprobs - old_logprobs)
    unclipped = ratio * advantage
    clipped = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * advantage
    denominator = mask.sum().clamp_min(1)
    return -(torch.minimum(unclipped, clipped) * mask).sum() / denominator


def token_logprobs(model, input_ids):
    import torch

    outputs = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                    use_cache=False)
    logits = outputs.logits[:, :-1, :]
    labels = input_ids[:, 1:]
    return logits.log_softmax(dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)[0]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parameter_sha256(model) -> str:
    """Hash actual tensor values, not serialization headers or timestamps."""
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(parameter.shape)).encode("ascii"))
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def verify_frozen_data(freeze_path: Path) -> dict:
    """Fail closed if any recorded benchmark file changed after the freeze."""
    frozen = json.loads(freeze_path.read_text())
    hashes = frozen.get("file_hashes", {})
    if not hashes or "pairs.jsonl" not in hashes or "corpus.jsonl" not in hashes:
        raise ValueError("Incomplete frozen benchmark manifest")
    data_root = freeze_path.parent.resolve()
    for name, expected in hashes.items():
        path = (data_root / name).resolve()
        if path.parent != data_root or not path.is_file():
            raise ValueError(f"Invalid/missing frozen file: {name}")
        if file_sha256(path) != expected:
            raise ValueError(f"Frozen benchmark hash mismatch: {name}")
    return frozen


def train(config: dict, arm: str, output: Path, device: str = "auto",
          max_pairs: int | None = None) -> dict:
    import torch
    import transformers

    from .engine import run_episode
    from .model import HFPolicy, ConstrainedHFPolicy, seed_everything, candidate_log_distribution
    from .rewards import evaluate_reward

    if arm not in {"answer", "evidence"}:
        raise ValueError("arm must be answer or evidence")
    if config.get("beta", 0) != 0:
        raise ValueError("This local implementation supports beta=0 only")
    if config.get("updates_per_group", 1) != 1:
        raise ValueError("This audited configuration uses one optimizer update/group")
    freeze_path = Path("data/freeze_manifest.json")
    if not freeze_path.exists():
        raise RuntimeError("Freeze the test data before any training")
    verify_frozen_data(freeze_path)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite prior training: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    seed = int(config["seed"])
    seed_everything(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    constrained = config.get("policy_class") == "constrained_action_HF"
    policy_class = ConstrainedHFPolicy if constrained else HFPolicy
    policy = policy_class.load(config["model_path"], device=device, sample=True,
                           temperature=float(config["temperature"]),
                           top_p=float(config["top_p"]),
                           max_context_tokens=int(config["max_context_tokens"]))
    model = policy.model
    model.eval()
    initial_hash = parameter_sha256(model)
    corpus = _read_jsonl(Path("data/corpus.jsonl"))
    pairs = [p for p in _read_jsonl(Path("data/pairs.jsonl")) if p["split"] == "train"]
    pairs.sort(key=lambda pair: pair["id"])
    random.Random(seed).shuffle(pairs)
    if max_pairs is not None:
        pairs = pairs[:max_pairs]
    schedule = [(epoch, pair, condition) for epoch in range(int(config["epochs"]))
                for pair in pairs for condition in ("complete", "missing")]
    shared_config = dict(config)
    shared_signature = hashlib.sha256(json.dumps(shared_config, sort_keys=True).encode()).hexdigest()
    manifest = {
        "status": "running", "source_mode": "real_gradient_training",
        "arm": arm, "started_utc": datetime.now(timezone.utc).isoformat(),
        "device": policy.device, "torch": torch.__version__,
        "transformers": transformers.__version__, "python": platform.python_version(),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "initial_parameter_sha256": initial_hash,
        "data_sha256": {str(p): file_sha256(p) for p in [
            Path("data/corpus.jsonl"), Path("data/pairs.jsonl"), freeze_path]},
        "shared_config_sha256": shared_signature,
        "test_data_used_for_training": False, "train_pair_count": len(pairs),
        "planned_groups": len(schedule), "group_size": config["group_size"],
        "beta": 0, "reference_model": None,
        "optimizer": "AdamW", "rollout_mode": "on_policy",
        "loss": ("mean trajectory mean categorical-action clipped GRPO surrogate"
                 if constrained else "mean trajectory mean policy-token clipped GRPO surrogate"),
        "policy_class": config.get("policy_class"),
        "action_distribution": ("softmax(mean LM continuation token logprobs)"
                                if constrained else "unrestricted autoregressive tokens"),
        "reward_implementation": "searchr1.rewards.evaluate_reward",
        "limitations": ["single seed", "tiny data", "small model", "beta=0", "local implementation"]
                        + (["finite observable action grammar; not free-form Search-R1"] if constrained else []),
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.0)))
    start = time.monotonic()
    zero_variance_groups = 0
    nonzero_gradient_groups = 0
    cumulative_rollouts = 0
    log_handle = (output / "training_log.jsonl").open("w")
    trajectory_handle = (output / "rollouts.jsonl").open("w")
    try:
        for group_index, (epoch, pair, condition) in enumerate(schedule):
            group_start = time.monotonic()
            traces = []
            rewards = []
            encodings = []
            old_logprobs = []
            for rollout_index in range(int(config["group_size"])):
                trace = run_episode(
                    policy, pair, condition, corpus,
                    max_searches=int(config["max_searches"]),
                    max_new_tokens=int(config["max_new_tokens"]),
                    max_total_policy_tokens=int(config.get("max_total_policy_tokens", 288)),
                    topk=int(config["retriever_top_k"]))
                validate_rollout_prefixes(policy.tokenizer, trace["segments"])
                encoded = encode_segments(policy.tokenizer, trace["segments"])
                if constrained:
                    actions = [s for s in trace["segments"] if s["owner"] == "policy"]
                    for action in actions:
                        if not all(k in action for k in ["candidate_token_ids", "choice", "action_logprob"]):
                            raise ValueError("Constrained trace lost candidate distribution metadata")
                    old_lp = torch.tensor([s["action_logprob"] for s in actions],
                                          dtype=torch.float32, device=policy.device)
                else:
                    inputs = torch.tensor([encoded["input_ids"]], device=policy.device)
                    with torch.no_grad():
                        old_lp = token_logprobs(model, inputs).detach()
                reward = float(evaluate_reward(trace, pair, condition, arm))
                trace.update({"arm": arm, "epoch": epoch, "group_index": group_index,
                              "rollout_index": rollout_index, "reward": reward})
                trajectory_handle.write(json.dumps(trace, ensure_ascii=False) + "\n")
                traces.append(trace)
                rewards.append(reward)
                encodings.append(encoded)
                old_logprobs.append(old_lp)
            trajectory_handle.flush()
            cumulative_rollouts += len(traces)
            advantages = normalized_group_advantages(rewards).to(policy.device)
            is_zero_group = bool((advantages == 0).all().item())
            zero_variance_groups += int(is_zero_group)
            optimizer.zero_grad(set_to_none=True)
            losses = []
            # Even a zero-variance group executes real autograd. Weight decay is
            # zero, so no spurious change is introduced when there is no signal.
            for trace, encoded, old_lp, advantage in zip(traces, encodings, old_logprobs, advantages):
                if constrained:
                    # Backprop one decision at a time. This is mathematically
                    # the same mean-action surrogate but bounds MPS memory.
                    actions = [s for s in trace["segments"] if s["owner"] == "policy"]
                    sequence_loss = 0.0
                    for action_index, action in enumerate(actions):
                        distribution = candidate_log_distribution(
                            model, action["prefix_token_ids"], action["candidate_token_ids"],
                            policy.device, float(config["temperature"]))
                        lp = distribution[action["choice"]].reshape(1)
                        loss = grpo_surrogate(lp, old_lp[action_index:action_index + 1],
                                              advantage, torch.ones_like(lp),
                                              float(config["clip_epsilon"]))
                        (loss / (len(traces) * len(actions))).backward()
                        sequence_loss += float(loss.detach().cpu()) / len(actions)
                    losses.append(sequence_loss)
                    continue
                inputs = torch.tensor([encoded["input_ids"]], device=policy.device)
                lp = token_logprobs(model, inputs)
                # Free-form sampling uses the same temperature as the target
                # distribution. top_p must be 1 to avoid support mismatch.
                if float(config["temperature"]) != 1 or float(config["top_p"]) != 1:
                    raise ValueError("Free-form audited GRPO requires temperature=1, top_p=1")
                mask = torch.tensor(encoded["loss_mask"][1:], device=policy.device, dtype=lp.dtype)
                loss = grpo_surrogate(lp, old_lp, advantage, mask,
                                      float(config["clip_epsilon"]))
                (loss / len(traces)).backward()
                losses.append(float(loss.detach().cpu()))
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(config["max_grad_norm"])).detach().cpu())
            if not math.isfinite(grad_norm):
                raise FloatingPointError("Non-finite gradient; checkpoint not accepted")
            nonzero_gradient_groups += int(grad_norm > 0)
            optimizer.step()
            row = {"group_index": group_index, "epoch": epoch, "case_id": pair["id"],
                   "condition": condition, "rewards": rewards,
                   "advantages": advantages.detach().cpu().tolist(),
                   "zero_variance": is_zero_group, "grad_norm_before_clip": grad_norm,
                   "loss_mean": sum(losses) / len(losses),
                   "policy_tokens": [sum(x["loss_mask"]) for x in encodings],
                   "retrieval_tokens": [sum(o == "retrieval" for o in x["owners"]) for x in encodings],
                   "group_seconds": time.monotonic() - group_start,
                   "elapsed_seconds": time.monotonic() - start,
                   "cumulative_rollouts": cumulative_rollouts}
            log_handle.write(json.dumps(row) + "\n")
            log_handle.flush()
            print(json.dumps(row), flush=True)
            if group_index == 0:
                (output / "mask_audit.json").write_text(json.dumps(encodings[0], indent=2))
        policy.save(output / "checkpoint")
        # Optimizer state makes the checkpoint resumable and independently
        # proves this was an optimizer run rather than a copied inference model.
        torch.save({"optimizer": optimizer.state_dict(), "completed_groups": len(schedule),
                    "torch_rng_state": torch.get_rng_state(), "seed": seed},
                   output / "optimizer.pt")
        final_hash = parameter_sha256(model)
        manifest.update({
            "status": "completed", "finished_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.monotonic() - start,
            "completed_groups": len(schedule), "rollouts": cumulative_rollouts,
            "zero_variance_groups": zero_variance_groups,
            "nonzero_gradient_groups": nonzero_gradient_groups,
            "final_parameter_sha256": final_hash,
            "weights_changed": initial_hash != final_hash,
            "effective_learning_observed": initial_hash != final_hash and nonzero_gradient_groups > 0,
            "checkpoint_sha256": {str(p.relative_to(output)): file_sha256(p)
                                  for p in (output / "checkpoint").iterdir() if p.is_file()},
            "optimizer_sha256": file_sha256(output / "optimizer.pt"),
        })
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    except Exception as exc:
        manifest.update({"status": "failed", "error": repr(exc),
                         "elapsed_seconds": time.monotonic() - start,
                         "rollouts": cumulative_rollouts})
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        raise
    finally:
        log_handle.close()
        trajectory_handle.close()
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.json")
    parser.add_argument("--arm", choices=["answer", "evidence"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--max-pairs", type=int, help="Diagnostic subset; never label as the full experiment")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    result = train(config, args.arm, Path(args.output), args.device, args.max_pairs)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
