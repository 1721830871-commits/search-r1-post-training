"""Independent action probability/target alignment checks with positional logits.

These are deterministic mathematical tests, not pretrained-model experiments.
"""
from types import SimpleNamespace

import torch

from searchr1.model import candidate_log_distribution


class PositionalLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        values = torch.tensor([
            [0., 1., 2., 3., 4.], [4., 0., 1., 2., 3.],
            [3., 4., 0., 1., 2.], [2., 3., 4., 0., 1.],
            [1., 2., 3., 4., 0.], [0., 4., 3., 2., 1.],
            [1., 0., 4., 3., 2.], [2., 1., 0., 4., 3.],
        ])
        self.position_logits = torch.nn.Parameter(values)

    def forward(self, input_ids, logits_to_keep, **kwargs):
        logits = self.position_logits[:input_ids.shape[1]][-logits_to_keep:]
        return SimpleNamespace(logits=logits.unsqueeze(0))


def test_candidate_target_positions_match_bruteforce_causal_scoring():
    model = PositionalLM()
    prefix = [0, 3, 4, 2]
    candidates = [[1, 2], [3, 4, 1]]
    actual = candidate_log_distribution(model, prefix, candidates, "cpu")
    expected_scores = []
    # In causal LM scoring, position j predicts token j+1. The first action
    # target is therefore predicted at the final prefix position, P-1.
    for action in candidates:
        scores = []
        for j, target in enumerate(action):
            scores.append(model.position_logits[len(prefix) - 1 + j].log_softmax(0)[target])
        expected_scores.append(torch.stack(scores).mean())
    expected = torch.stack(expected_scores).log_softmax(0)
    torch.testing.assert_close(actual, expected)


def test_prompt_and_retrieval_predictions_are_not_direct_action_targets():
    model = PositionalLM()
    prefix = [0, 3, 4, 2]  # prompt and retrieved tokens; all conditioning.
    log_distribution = candidate_log_distribution(model, prefix, [[1, 2], [3, 4, 1]], "cpu")
    (-log_distribution[0]).backward()
    # Positions 0..P-2 would predict further prefix tokens. None are targets.
    assert torch.count_nonzero(model.position_logits.grad[:len(prefix) - 1]) == 0
    # P-1 predicts the first policy action token and must remain trainable.
    assert torch.count_nonzero(model.position_logits.grad[len(prefix) - 1:]) > 0
