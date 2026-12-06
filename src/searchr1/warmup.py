"""Train-only shared SFT warmup before a separately labelled free-form GRPO run.

This is actual supervised gradient training on scripted gold train trajectories.
It is NOT RL, NOT Search-R1-Zero, and NOT evidence of autonomous tool use. The
resulting *same checkpoint* must initialize no-RL and both subsequent RL arms.
Existing constrained-experiment code and its frozen protocol are left intact.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from .engine import ScriptedPolicy, run_episode
from .masking import encode_segments
from .model import HFPolicy, seed_everything
from .rewards import assess
from .train import file_sha256, parameter_sha256, token_logprobs, verify_frozen_data


def teacher_actions(pair: dict, condition: str) -> list[str]:
    """Explicit gold supervision. Caller must filter to training split first."""
    if pair["split"] != "train":
        raise ValueError("Gold supervision is allowed for train examples only")
    actions = [f'<search>{pair["entity"]}</search>',
               f'<search>{pair["bridge"]}</search>']
    if condition == "complete":
        actions.append(f'<answer>{pair["answer"]}</answer>'
                       f'<cite>{pair["hop1_id"]},{pair["hop2_id"]}</cite>')
    elif condition == "missing":
        actions.append(f'<abstain>No birthplace evidence for {pair["bridge"]}.</abstain>')
    else:
        raise ValueError(f"Unknown evidence condition: {condition}")
    return actions


def build_teacher_data(policy: HFPolicy, pairs: list[dict], corpus: list[dict]) -> list[dict]:
    traces = []
    for pair in sorted(pairs, key=lambda p: p["id"]):
        if pair["split"] != "train":
            raise ValueError("Refusing non-training pair in SFT data")
        for condition in ("complete", "missing"):
            teacher = ScriptedPolicy(teacher_actions(pair, condition))
            # Same chat template and environment prompt as the HF inference
            # arms; actions themselves remain labelled scripted supervision.
            teacher.format_prompt = policy.format_prompt
            trace = run_episode(teacher, pair, condition, corpus,
                                max_searches=2, max_new_tokens=96,
                                max_total_policy_tokens=288, topk=1)
            trace["source_mode"] = "scripted_gold_train_supervision_for_SFT_only"
            trace["supervision_is_autonomous_inference"] = False
            for segment in trace["segments"]:
                if segment["owner"] == "policy":
                    segment["token_ids"] = policy.tokenizer.encode(
                        segment["text"], add_special_tokens=False)
                    if len(segment["token_ids"]) > 96:
                        raise ValueError("Teacher action exceeds the shared per-action budget")
            trace["policy_token_count"] = sum(len(s["token_ids"]) for s in trace["segments"]
                                               if s["owner"] == "policy")
            if trace["policy_token_count"] > 288:
                raise ValueError("Teacher trajectory exceeds shared total policy budget")
            assessment = assess(trace, pair, condition)
            if not assessment["pair_side_correct"]:
                raise ValueError(f"Gold teacher fails actual retrieval/support audit: {pair['id']}/{condition}: {assessment}")
            trace["teacher_assessment"] = assessment
            traces.append(trace)
    return traces


def train_warmup(model_path: str, output: Path, device: str = "auto", epochs: int = 8,
                 learning_rate: float = 5e-5, seed: int = 17) -> dict:
    import torch
    import transformers

    freeze_path = Path("data/freeze_manifest.json")
    verify_frozen_data(freeze_path)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite warmup outputs: {output}")
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    policy = HFPolicy.load(model_path, device=device, sample=False, temperature=1.0)
    model = policy.model
    pairs = [json.loads(line) for line in Path("data/pairs.jsonl").read_text().splitlines()
             if line.strip() and json.loads(line)["split"] == "train"]
    corpus = [json.loads(line) for line in Path("data/corpus.jsonl").read_text().splitlines() if line.strip()]
    initial_hash = parameter_sha256(model)
    traces = build_teacher_data(policy, pairs, corpus)
    encodings = [encode_segments(policy.tokenizer, trace["segments"]) for trace in traces]
    with (output / "teacher_rollouts.jsonl").open("w") as handle:
        for trace in traces:
            handle.write(json.dumps(trace, ensure_ascii=False) + "\n")
    (output / "mask_audit.json").write_text(json.dumps(encodings[0], indent=2))
    config = {"training_kind": "shared_supervised_warmup_NOT_RL", "seed": seed,
              "epochs": epochs, "learning_rate": learning_rate, "weight_decay": 0.0,
              "batch_size": 1, "max_grad_norm": 1.0, "precision": "float32",
              "parameterization": "full_parameters", "model_path": model_path,
              "supervision": "scripted gold train-only interleaved trajectories",
              "policy_token_loss_only": True, "initial_train_pairs": len(pairs),
              "teacher_trajectories": len(traces), "planned_steps": epochs * len(traces),
              "not_allowed_claims": ["RL", "Search-R1-Zero", "autonomous teacher rollout",
                                     "test supervision", "paper scale reproduction"]}
    (output / "config.json").write_text(json.dumps(config, indent=2))
    manifest = {"status": "running", "source_mode": "real_supervised_gradient_training",
                "started_utc": datetime.now(timezone.utc).isoformat(), "device": policy.device,
                "python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "config": config,
                "initial_parameter_sha256": initial_hash,
                "train_pair_ids": sorted(p["id"] for p in pairs),
                "test_or_dev_labels_used_for_loss": False,
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "data_sha256": {str(p): file_sha256(p) for p in [Path("data/corpus.jsonl"),
                                                                 Path("data/pairs.jsonl"), freeze_path]},
                "teacher_rollouts_sha256": file_sha256(output / "teacher_rollouts.jsonl"),
                "implementation_sha256": file_sha256(Path(__file__)),
                "loss": "negative mean logprob of gold policy tokens; prompt/retrieval direct targets masked"}
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0)
    model.train()
    started = time.monotonic()
    losses = []
    nonzero_steps = 0
    completed = 0
    log = (output / "training_log.jsonl").open("w")
    try:
        for epoch in range(epochs):
            order = list(range(len(traces)))
            random.Random(seed + epoch).shuffle(order)
            for index in order:
                trace, encoded = traces[index], encodings[index]
                inputs = torch.tensor([encoded["input_ids"]], device=policy.device)
                mask = torch.tensor(encoded["loss_mask"][1:], device=policy.device, dtype=torch.float32)
                if mask.sum().item() <= 0:
                    raise ValueError("SFT trajectory has no policy targets")
                optimizer.zero_grad(set_to_none=True)
                logprobs = token_logprobs(model, inputs)
                loss = -(logprobs * mask).sum() / mask.sum()
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).detach().cpu())
                value = float(loss.detach().cpu())
                if not math.isfinite(value) or not math.isfinite(grad_norm):
                    raise FloatingPointError("Non-finite supervised loss or gradient")
                optimizer.step()
                losses.append(value)
                nonzero_steps += int(grad_norm > 0)
                completed += 1
                row = {"step": completed, "epoch": epoch, "case_id": trace["case_id"],
                       "condition": trace["condition"], "masked_policy_nll": value,
                       "grad_norm_before_clip": grad_norm,
                       "policy_targets": int(mask.sum().item()),
                       "retrieval_tokens_masked": sum(o == "retrieval" for o in encoded["owners"]),
                       "elapsed_seconds": time.monotonic() - started}
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)
        model.eval()
        policy.save(output / "checkpoint")
        torch.save({"optimizer": optimizer.state_dict(), "completed_steps": completed,
                    "torch_rng_state": torch.get_rng_state(), "seed": seed}, output / "optimizer.pt")
        final_hash = parameter_sha256(model)
        manifest.update({"status": "completed", "finished_utc": datetime.now(timezone.utc).isoformat(),
                         "completed_steps": completed, "nonzero_gradient_steps": nonzero_steps,
                         "elapsed_seconds": time.monotonic() - started,
                         "final_parameter_sha256": final_hash, "weights_changed": final_hash != initial_hash,
                         "first_epoch_mean_nll": sum(losses[:len(traces)]) / len(traces),
                         "last_epoch_mean_nll": sum(losses[-len(traces):]) / len(traces),
                         "checkpoint_sha256": {str(p.relative_to(output)): file_sha256(p)
                                               for p in (output / "checkpoint").iterdir() if p.is_file()},
                         "optimizer_sha256": file_sha256(output / "optimizer.pt")})
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    except Exception as error:
        manifest.update({"status": "failed", "error": repr(error), "completed_steps": completed,
                         "elapsed_seconds": time.monotonic() - started})
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        raise
    finally:
        log.close()
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/SmolLM2-135M-Instruct")
    parser.add_argument("--output", default="artifacts/freeform/warmup")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    result = train_warmup(args.model, Path(args.output), args.device, args.epochs, args.learning_rate, args.seed)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
