import hashlib
import json
import math
from types import SimpleNamespace

import pytest
import torch

from searchr1.model import candidate_log_distribution
from searchr1.train import grpo_surrogate, normalized_group_advantages, verify_frozen_data


def test_group_relative_advantage_uses_same_prompt_group_and_population_std():
    advantages = normalized_group_advantages([0.0, 0.0, 1.0, 1.0])
    torch.testing.assert_close(advantages, torch.tensor([-1.0, -1.0, 1.0, 1.0]))
    assert normalized_group_advantages([1.0] * 4).tolist() == [0.0] * 4


@pytest.mark.parametrize("ratio,advantage,expected,gradient_zero", [
    (1.5, 2.0, -2.4, True),
    (0.5, -2.0, 1.6, True),
    (1.5, -2.0, 3.0, False),
])
def test_clipped_surrogate_covers_both_advantage_signs(ratio, advantage, expected, gradient_zero):
    lp = torch.tensor([math.log(ratio)], requires_grad=True)
    loss = grpo_surrogate(lp, torch.zeros(1), torch.tensor(advantage), torch.ones(1))
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert bool(lp.grad.item() == 0) == gradient_zero


def test_real_gradient_update_changes_parameters_when_group_has_reward_variance():
    logits = torch.nn.Parameter(torch.tensor([0.0, 0.0]))
    optimizer = torch.optim.SGD([logits], lr=0.1)
    old = logits.log_softmax(dim=0).detach()
    advantages = normalized_group_advantages([1.0, 0.0])
    loss = grpo_surrogate(logits.log_softmax(dim=0), old, advantages, torch.ones(2))
    loss.backward()
    optimizer.step()
    assert logits[0].item() > logits[1].item()


def test_frozen_manifest_is_verified_not_merely_present(tmp_path):
    hashes = {}
    for name in ["corpus.jsonl", "pairs.jsonl"]:
        content = b"{}\n"
        (tmp_path / name).write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    manifest = tmp_path / "freeze_manifest.json"
    manifest.write_text(json.dumps({"file_hashes": hashes}))
    verify_frozen_data(manifest)
    (tmp_path / "corpus.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_frozen_data(manifest)


def test_candidate_distribution_is_normalized_and_context_is_never_a_target():
    class FakeLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.values = torch.nn.Parameter(torch.tensor([0.0, 1.0, 2.0, 3.0]))
            self.calls = []

        def forward(self, input_ids, logits_to_keep, **kwargs):
            self.calls.append((input_ids.tolist()[0], logits_to_keep))
            logits = self.values.reshape(1, 1, 4).expand(1, logits_to_keep, 4)
            return SimpleNamespace(logits=logits)

    model = FakeLM()
    logp = candidate_log_distribution(model, [0, 3, 2], [[1, 2], [2, 1]], "cpu")
    # Same multiset of candidate targets => identical length-normalized score.
    torch.testing.assert_close(logp.exp(), torch.tensor([0.5, 0.5]))
    assert model.calls == [([0, 3, 2, 1], 2), ([0, 3, 2, 2], 2)]
    (-logp[0]).backward()
    assert torch.isfinite(model.values.grad).all()


def test_candidate_softmax_normalization_participates_in_gradient():
    class FakeLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.values = torch.nn.Parameter(torch.tensor([0.0, 0.0, 0.0]))

        def forward(self, input_ids, logits_to_keep, **kwargs):
            return SimpleNamespace(logits=self.values.reshape(1, 1, 3).expand(1, logits_to_keep, 3))

    model = FakeLM()
    dist = candidate_log_distribution(model, [0], [[1], [2]], "cpu")
    (-dist[0]).backward()
    assert model.values.grad[1].item() < 0
    assert model.values.grad[2].item() > 0
