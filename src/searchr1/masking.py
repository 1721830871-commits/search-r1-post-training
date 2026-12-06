"""Segment-preserving tokenization and explicit policy ownership.

Prompt and retrieval tokens are context, never prediction targets. Generated
tokens retain the exact ids sampled by the model; we never retokenize them.
"""
from __future__ import annotations

from typing import Any


def encode_segments(tokenizer: Any, segments: list[dict], add_bos: bool = True) -> dict:
    ids: list[int] = []
    mask: list[int] = []
    owners: list[str] = []
    spans: list[dict] = []
    bos = getattr(tokenizer, "bos_token_id", None)
    if add_bos and bos is not None:
        ids.append(int(bos))
        mask.append(0)
        owners.append("prompt")
    for index, segment in enumerate(segments):
        owner = segment["owner"]
        if owner not in {"prompt", "policy", "retrieval"}:
            raise ValueError(f"Unknown token owner: {owner}")
        token_ids = segment.get("token_ids")
        if token_ids is None:
            token_ids = tokenizer.encode(segment["text"], add_special_tokens=False)
        token_ids = [int(t) for t in token_ids]
        start = len(ids)
        ids.extend(token_ids)
        mask.extend([int(owner == "policy")] * len(token_ids))
        owners.extend([owner] * len(token_ids))
        spans.append({"segment": index, "owner": owner, "start": start,
                      "end": len(ids), "text": segment.get("text", "")})
    if not ids:
        raise ValueError("Cannot encode an empty context without a BOS token")
    return {"input_ids": ids, "loss_mask": mask, "owners": owners, "spans": spans}


def validate_rollout_prefixes(tokenizer: Any, segments: list[dict]) -> None:
    """Require training inputs to match the actual sampling contexts exactly."""
    for i, segment in enumerate(segments):
        if segment["owner"] != "policy":
            continue
        if "token_ids" not in segment:
            raise ValueError("Real policy rollout lacks original sampled token_ids")
        observed = segment.get("prefix_token_ids")
        if observed is None:
            raise ValueError("Real policy rollout lacks prefix_token_ids for audit")
        expected = encode_segments(tokenizer, segments[:i])["input_ids"]
        if list(observed) != expected:
            raise ValueError("Sampling/training context mismatch at policy segment")


def shifted_policy_targets(encoded: dict) -> list[int]:
    """Mask accompanying next-token labels; mask[i] belongs to token i."""
    return encoded["loss_mask"][1:]
