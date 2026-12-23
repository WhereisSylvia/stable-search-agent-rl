"""Deterministic CPU fixtures: B=4, G=4, L=128; no model or tokenizer."""

import numpy as np
import torch

B, G, L = 4, 4, 128


def make_mock_rollouts():
    """Return fresh tensor/non-tensor fields, deliberately colliding local UIDs.

    Groups: nq/0 all wrong, nq/1 all right, hotpotqa/0 mixed 2/4,
    hotpotqa/1 mixed 1/4. Rewards are placed on each row's last valid token.
    """
    n = B * G
    row_id = torch.arange(n, dtype=torch.long, device='cpu')
    lengths = L - row_id
    attention_mask = (torch.arange(L, device='cpu').unsqueeze(0) < lengths.unsqueeze(1)).long()
    responses = (row_id.unsqueeze(1) * L + torch.arange(L, device='cpu') + 1) * attention_mask
    scores = torch.tensor(
        [0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1],
        dtype=torch.float32, device='cpu'
    )
    token_rewards = torch.zeros((n, L), dtype=torch.float32, device='cpu')
    token_rewards[row_id, lengths - 1] = scores
    tensors = {
        'row_id': row_id,
        'responses': responses,
        'attention_mask': attention_mask,
        'token_level_rewards': token_rewards,
        'old_log_probs': -torch.ones((n, L), dtype=torch.float32, device='cpu') * attention_mask,
    }
    labels = np.empty(n, dtype=object)
    for i in range(n):
        labels[i] = {'ground_truth': {'target': [f'answer-{i // G}']}, 'row_id': i}
    non_tensors = {
        'uid': np.repeat(np.array([0, 1, 0, 1], dtype=object), G),
        'data_source': np.repeat(np.array(['nq', 'nq', 'hotpotqa', 'hotpotqa'], dtype=object), G),
        'reward_model': labels,
        'trajectory_id': [f'traj-{i}' for i in range(n)],
    }
    return tensors, non_tensors
