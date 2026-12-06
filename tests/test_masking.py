from types import SimpleNamespace

import pytest
import torch

from searchr1.masking import encode_segments, shifted_policy_targets, validate_rollout_prefixes
from searchr1.train import grpo_surrogate, token_logprobs


class BoundaryTokenizer:
    bos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        # A cross-boundary merge would produce an entirely different token.
        if text == "AB":
            return [99]
        return [ord(character) for character in text]


def test_segments_do_not_merge_and_generated_ids_are_preserved():
    tokenizer = BoundaryTokenizer()
    encoded = encode_segments(tokenizer, [
        {"owner": "prompt", "text": "A"},
        {"owner": "retrieval", "text": "B"},
        {"owner": "policy", "text": "decoded form differs", "token_ids": [17, 18]},
    ])
    assert encoded["input_ids"] == [0, 65, 66, 17, 18]
    assert encoded["loss_mask"] == [0, 0, 0, 1, 1]
    assert shifted_policy_targets(encoded) == [0, 0, 1, 1]


def test_multiturn_generated_query_and_answer_have_targets_but_information_does_not():
    encoded = encode_segments(BoundaryTokenizer(), [
        {"owner": "prompt", "text": "P"},
        {"owner": "policy", "text": "Q"},
        {"owner": "retrieval", "text": "FACT"},
        {"owner": "policy", "text": "A"},
    ])
    assert encoded["owners"] == ["prompt", "prompt", "policy", "retrieval",
                                  "retrieval", "retrieval", "retrieval", "policy"]
    assert encoded["loss_mask"] == [0, 0, 1, 0, 0, 0, 0, 1]
    assert encoded["spans"][2]["start"] == 3
    assert encoded["spans"][2]["end"] == 7


def test_exact_sampling_prefix_required_for_training():
    tokenizer = BoundaryTokenizer()
    segments = [{"owner": "prompt", "text": "P"},
                {"owner": "policy", "text": "Q", "token_ids": [17],
                 "prefix_token_ids": [0, 80]}]
    validate_rollout_prefixes(tokenizer, segments)
    segments[1]["prefix_token_ids"] = [80]
    with pytest.raises(ValueError, match="context mismatch"):
        validate_rollout_prefixes(tokenizer, segments)


def test_retrieval_logprob_targets_have_exactly_zero_direct_gradient():
    torch.manual_seed(4)

    class TinyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(10, 4)
            self.head = torch.nn.Linear(4, 10)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=self.head(self.embedding(input_ids)))

    # indices: prompt=0, policy=1, retrieval=2,3, policy=4.
    inputs = torch.tensor([[0, 1, 2, 3, 4]])
    lp = token_logprobs(TinyLM(), inputs)
    lp.retain_grad()
    mask = torch.tensor([1.0, 0.0, 0.0, 1.0])
    loss = grpo_surrogate(lp, lp.detach(), torch.tensor(1.0), mask)
    loss.backward()
    assert lp.grad.tolist() == [-0.5, 0.0, 0.0, -0.5]
    # This tests direct targets, not attention pathways. A retrieved token can
    # still affect later action probabilities as conditioning context.
