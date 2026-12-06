"""Local Hugging Face inference. No remote model API or billed service."""
from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any

from .masking import encode_segments


def seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str = "auto") -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class HFPolicy:
    source_mode = "real_model_inference"

    def __init__(self, model: Any, tokenizer: Any, device: str,
                 sample: bool = True, temperature: float = 0.8,
                 top_p: float = 1.0, max_context_tokens: int = 4096):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.sample = sample
        self.temperature = temperature
        self.top_p = top_p
        self.max_context_tokens = max_context_tokens

    @classmethod
    def load(cls, path: str, device: str = "auto", sample: bool = True,
             temperature: float = 0.8, top_p: float = 1.0,
             max_context_tokens: int = 4096) -> "HFPolicy":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        chosen = choose_device(device)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True,
                                                   trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False,
            torch_dtype=torch.float32, attn_implementation="eager")
        model.to(chosen)
        model.eval()  # Eval disables dropout; gradients remain enabled in training.
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        return cls(model, tokenizer, chosen, sample, temperature, top_p,
                   max_context_tokens)

    def generate(self, prefix: str, max_new_tokens: int = 96,
                 segments: list[dict] | None = None) -> dict:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        encoded = encode_segments(self.tokenizer, segments or [
            {"owner": "prompt", "text": prefix}])
        prefix_ids = encoded["input_ids"]
        if len(prefix_ids) + max_new_tokens > self.max_context_tokens:
            raise ValueError("Context budget exceeded; refusing silent truncation")
        tokenizer = self.tokenizer
        prefix_length = len(prefix_ids)

        class StopAfterAction(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                new_text = tokenizer.decode(input_ids[0, prefix_length:],
                                            skip_special_tokens=True)
                # A final answer may carry a following <cite> block.
                return any(close in new_text for close in
                           ("</search>", "</cite>", "</abstain>"))

        inputs = torch.tensor([prefix_ids], device=self.device, dtype=torch.long)
        kwargs = {"input_ids": inputs, "attention_mask": torch.ones_like(inputs),
                  "max_new_tokens": max_new_tokens, "do_sample": self.sample,
                  "pad_token_id": self.tokenizer.pad_token_id,
                  "eos_token_id": self.tokenizer.eos_token_id,
                  "stopping_criteria": StoppingCriteriaList([StopAfterAction()]),
                  "use_cache": True}
        if self.sample:
            kwargs.update(temperature=self.temperature, top_p=self.top_p,
                          top_k=0)
        with torch.inference_mode():
            output = self.model.generate(**kwargs)
        generated = output[0, prefix_length:].tolist()
        return {"text": self.tokenizer.decode(generated, skip_special_tokens=True),
                "token_ids": generated, "prefix_token_ids": prefix_ids,
                "source_mode": self.source_mode}

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(directory, safe_serialization=True)
        self.tokenizer.save_pretrained(directory)

    def format_prompt(self, text: str) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False,
            add_generation_prompt=True)


def candidate_log_distribution(model: Any, prefix_ids: list[int],
                               candidate_ids: list[list[int]], device: str,
                               temperature: float = 1.0):
    """Actual categorical policy: softmax(mean autoregressive token logprob).

    All alternatives are normalized together. Only candidate token predictions
    contribute directly; retrieved/prompt tokens are causal conditioning. This
    policy is intentionally different from unrestricted token sampling.
    """
    import torch

    scores = []
    for continuation in candidate_ids:
        if not continuation:
            raise ValueError("Empty candidate action")
        # Predict candidate[0] at the last prefix position and candidate[i] at
        # candidate[i-1]. logits_to_keep avoids allocating vocabulary logits
        # for every context token. SmolLM2's official Llama implementation
        # supports this argument; no custom remote model code is used.
        inputs = torch.tensor([prefix_ids + continuation[:-1]],
                              device=device, dtype=torch.long)
        outputs = model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                        use_cache=False, logits_to_keep=len(continuation))
        logits = outputs.logits[:, -len(continuation):, :]
        labels = torch.tensor([continuation], device=device, dtype=torch.long)
        logprobs = (logits / temperature).log_softmax(dim=-1)
        scores.append(logprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1).mean())
    return torch.stack(scores).log_softmax(dim=0)


class ConstrainedHFPolicy(HFPolicy):
    """LM-scored observable candidate actions, never gold-annotation actions."""
    source_mode = "real_model_constrained_action_inference"

    def generate(self, prefix: str, max_new_tokens: int = 96,
                 segments: list[dict] | None = None) -> dict:
        import torch
        from .action_space import generate_candidates

        segments = segments or [{"owner": "prompt", "text": prefix}]
        prefix_ids = encode_segments(self.tokenizer, segments)["input_ids"]
        candidates = generate_candidates(prefix, segments)
        # Budget constraints are part of the shared action space, never the
        # reward. All arms remove any action that cannot fit the same budget.
        actions = []
        encoded = []
        for candidate in candidates:
            ids = self.tokenizer.encode(candidate, add_special_tokens=False)
            if 0 < len(ids) <= max_new_tokens and len(prefix_ids) + len(ids) <= self.max_context_tokens:
                actions.append(candidate)
                encoded.append(ids)
        if not actions:
            raise RuntimeError("No observable candidate fits the shared token/context budget")
        with torch.no_grad():
            log_distribution = candidate_log_distribution(
                self.model, prefix_ids, encoded, self.device, self.temperature)
            probabilities = log_distribution.exp()
            if self.sample:
                # Sampling on CPU also supports MPS backends deterministically
                # under torch.manual_seed, without a remote inference service.
                choice = int(torch.multinomial(probabilities.cpu(), 1).item())
            else:
                choice = int(log_distribution.argmax().item())
        return {"text": actions[choice], "token_ids": encoded[choice],
                "prefix_token_ids": prefix_ids, "candidate_set": actions,
                "candidate_token_ids": encoded, "choice": choice,
                "action_logprob": float(log_distribution[choice].cpu()),
                "candidate_probabilities": probabilities.cpu().tolist(),
                "source_mode": self.source_mode}
