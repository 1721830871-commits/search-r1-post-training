"""Free-form sampling with an explicitly matched temperature distribution.

This module leaves all historical Search-R1 micro-experiment code unchanged.
Only temperature is allowed to warp logits: top-p=1, top-k=0, no repetition
penalty, no forced/suppressed tokens. The exact sampled token probabilities
are retained so a teacher-forced recomputation can be checked before updates.
"""
from __future__ import annotations

import math
from typing import Any

from searchr1.masking import encode_segments
from searchr1.model import HFPolicy


def validate_sampling(temperature: float, top_p: float = 1.0, top_k: int = 0) -> None:
    if not math.isfinite(float(temperature)) or float(temperature) <= 0:
        raise ValueError("temperature must be finite and positive")
    if float(top_p) != 1.0 or int(top_k) != 0:
        raise ValueError("Audited temperature policy requires top_p=1 and top_k=0")


def tempered_token_logprobs(model: Any, input_ids: Any, temperature: float = 1.0):
    """Next-token log probabilities of the actual temperature-warped policy."""
    import torch

    validate_sampling(temperature)
    output = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                   use_cache=False)
    logits = output.logits[:, :-1, :] / float(temperature)
    labels = input_ids[:, 1:]
    return logits.log_softmax(dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)[0]


class TemperaturePolicy(HFPolicy):
    source_mode = "real_model_freeform_temperature_inference"

    def __init__(self, model, tokenizer, device, sample=True, temperature=1.0,
                 top_p=1.0, max_context_tokens=4096):
        validate_sampling(temperature, top_p)
        if not sample and float(temperature) != 1.0:
            raise ValueError("Greedy inference has no temperature warper; use temperature=1 or sample=True")
        super().__init__(model, tokenizer, device, sample, temperature, top_p,
                         max_context_tokens)
        self._sampling_audits: list[dict] = []

    def generate(self, prefix: str, max_new_tokens: int = 96,
                 segments: list[dict] | None = None) -> dict:
        import torch
        from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

        encoded = encode_segments(self.tokenizer, segments or [
            {"owner": "prompt", "text": prefix}])
        prefix_ids = encoded["input_ids"]
        if len(prefix_ids) + max_new_tokens > self.max_context_tokens:
            raise ValueError("Context budget exceeded; no silent truncation")
        tokenizer = self.tokenizer
        prefix_length = len(prefix_ids)

        class StopAfterAction(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                text = tokenizer.decode(input_ids[0, prefix_length:], skip_special_tokens=True)
                return any(close in text for close in ("</search>", "</cite>", "</abstain>"))

        # A fresh GenerationConfig avoids inherited logits processors that
        # would otherwise invalidate the temperature-only loss distribution.
        generation = GenerationConfig(
            do_sample=self.sample, temperature=float(self.temperature) if self.sample else 1.0,
            top_p=1.0, top_k=0, typical_p=1.0, num_beams=1,
            repetition_penalty=1.0, no_repeat_ngram_size=0,
            max_new_tokens=max_new_tokens, min_length=0,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
            bos_token_id=getattr(tokenizer, "bos_token_id", None),
            return_dict_in_generate=True, output_scores=True, use_cache=True)
        inputs = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            output = self.model.generate(
                input_ids=inputs, attention_mask=torch.ones_like(inputs),
                generation_config=generation,
                stopping_criteria=StoppingCriteriaList([StopAfterAction()]))
            generated = output.sequences[0, prefix_length:].tolist()
            # Transformers returns scores after all sampling warpers, so this
            # independently records the distribution actually used to sample.
            sampled_logprobs = [float(score[0].log_softmax(dim=-1)[token].cpu())
                                for score, token in zip(output.scores, generated)]
        if len(sampled_logprobs) != len(generated):
            raise ValueError("Generation scores do not align with sampled tokens")
        audit = {"token_ids": generated, "prefix_token_ids": prefix_ids,
                 "sampled_token_logprobs": sampled_logprobs,
                 "sampling_temperature": float(self.temperature),
                 "top_p": 1.0, "top_k": 0}
        self._sampling_audits.append(audit)
        return {"text": tokenizer.decode(generated, skip_special_tokens=True),
                "token_ids": generated, "prefix_token_ids": prefix_ids,
                "source_mode": self.source_mode, **audit}

    def attach_sampling_audit(self, trace: dict) -> dict:
        actions = [s for s in trace["segments"] if s["owner"] == "policy"]
        if len(actions) != len(self._sampling_audits):
            raise ValueError("Unconsumed sampling audit / trace action mismatch")
        for action, audit in zip(actions, self._sampling_audits):
            if action.get("token_ids") != audit["token_ids"] or action.get("prefix_token_ids") != audit["prefix_token_ids"]:
                raise ValueError("Sampling audit describes a different action")
            action.update(audit)
        self._sampling_audits.clear()
        trace["sampling_temperature"] = float(self.temperature)
        trace["sampler_top_p"] = 1.0
        trace["sampler_top_k"] = 0
        return trace


def check_sampled_logprobs(trace: dict, encoded: dict, recomputed, tolerance=5e-4) -> float:
    """Check generated scores against the exact full-trajectory policy targets."""
    import torch

    sampled = [p for s in trace["segments"] if s["owner"] == "policy"
               for p in s["sampled_token_logprobs"]]
    mask = torch.tensor(encoded["loss_mask"][1:], device=recomputed.device, dtype=torch.bool)
    selected = recomputed[mask]
    if len(sampled) != selected.numel():
        raise ValueError("Sampled/recomputed policy token counts differ")
    expected = torch.tensor(sampled, dtype=selected.dtype, device=selected.device)
    error = float((selected - expected).abs().max().detach().cpu()) if sampled else 0.0
    if not math.isfinite(error) or error > tolerance:
        raise ValueError(f"Sampling/loss distribution mismatch: max_abs_error={error}, tolerance={tolerance}")
    return error
