from types import SimpleNamespace

import pytest
import torch

from searchr1_c.policy import TemperaturePolicy, check_sampled_logprobs, tempered_token_logprobs, validate_sampling
from searchr1_c.train import reward_variation_kind, validate_run_config
from searchr1.train import grpo_surrogate


class PositionalLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor([
            [3.0, 0.0, -1.0], [0.0, 2.0, -2.0], [-1.0, 0.0, 3.0], [1.0, -1.0, 0.0]
        ]))

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.logits[:input_ids.shape[1]].unsqueeze(0))


def test_temperature_and_next_token_alignment_match_manual_sampling_distribution():
    model = PositionalLM()
    ids = torch.tensor([[0, 1, 2, 0]])
    actual = tempered_token_logprobs(model, ids, temperature=2.0)
    expected = (model.logits[:-1] / 2).log_softmax(-1)[torch.arange(3), ids[0, 1:]]
    torch.testing.assert_close(actual, expected)
    assert not torch.allclose(actual, tempered_token_logprobs(model, ids, 1.0))


def test_sampled_probability_audit_detects_temperature_mismatch():
    model = PositionalLM()
    ids = torch.tensor([[0, 1, 2, 0]])
    sampled = tempered_token_logprobs(model, ids, 2.0).detach()
    trace = {"segments": [{"owner": "policy", "sampled_token_logprobs": sampled[1:].tolist()}]}
    encoded = {"loss_mask": [0, 0, 1, 1]}
    assert check_sampled_logprobs(trace, encoded, sampled) == 0
    with pytest.raises(ValueError, match="distribution mismatch"):
        check_sampled_logprobs(trace, encoded, tempered_token_logprobs(model, ids, 1.0))


def test_tempered_grpo_direct_context_target_gradients_remain_zero():
    model = PositionalLM()
    ids = torch.tensor([[0, 1, 2, 0]])
    lp = tempered_token_logprobs(model, ids, 1.5)
    # Target token 1 belongs to retrieval; target tokens 2/3 to policy.
    mask = torch.tensor([0.0, 1.0, 1.0])
    loss = grpo_surrogate(lp, lp.detach(), torch.tensor(1.0), mask)
    loss.backward()
    assert model.logits.grad[0].abs().sum() == 0
    assert model.logits.grad[1:3].abs().sum() > 0
    assert model.logits.grad[3].abs().sum() == 0


@pytest.mark.parametrize("temperature", [0, -1, float("inf"), float("nan")])
def test_invalid_sampling_temperatures_fail_closed(temperature):
    with pytest.raises(ValueError, match="temperature"):
        validate_sampling(temperature)


def test_test_split_cannot_be_used_for_phase_c_optimization():
    with pytest.raises(ValueError, match="test is forbidden"):
        validate_run_config({}, "test")


def test_top_p_or_top_k_truncation_is_not_silently_mismatched():
    with pytest.raises(ValueError, match="top_p=1"):
        validate_sampling(1.5, top_p=0.9)
    with pytest.raises(ValueError, match="top_p=1"):
        validate_sampling(1.5, top_k=5)


def test_budget_penalty_alone_is_not_answer_reward_diversity():
    result = reward_variation_kind([1, 1, 1, -1],
        [{"budget_ok": True}] * 3 + [{"budget_ok": False}], [True] * 4)
    assert result["budget_only_variation"]
    assert not result["task_reward_variation"]
    mixed = reward_variation_kind([0, 1, 1, -1],
        [{"budget_ok": True}] * 3 + [{"budget_ok": False}], [True] * 4)
    assert mixed["task_reward_variation"]
    assert not mixed["budget_only_variation"]


def test_format_failure_alone_does_not_count_as_semantic_answer_diversity():
    result = reward_variation_kind([1, 0], [{"budget_ok": True}] * 2, [True, False])
    assert result["format_only_variation"]
    assert not result["task_reward_variation"]


def test_greedy_temperature_audit_fails_closed():
    with pytest.raises(ValueError, match="Greedy inference"):
        TemperaturePolicy(None, None, "cpu", sample=False, temperature=1.5)
