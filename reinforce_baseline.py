"""REINFORCE with learned baseline (state-value critic).

Compared to vanilla REINFORCE, this subtracts V(s_t) from returns:
    A_t = G_t - V(s_t)
This keeps the policy gradient unbiased but reduces variance because the update
is centered around expected return at that state.
"""

from __future__ import annotations

import random
from typing import List

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from models import NetworkConfig, PolicyNetwork, ValueNetwork


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _discounted_returns(rewards: list[float], gamma: float, device: torch.device) -> torch.Tensor:
    returns = []
    g_t = 0.0
    for reward in reversed(rewards):
        g_t = reward + gamma * g_t
        returns.append(g_t)
    returns.reverse()
    return torch.tensor(returns, dtype=torch.float32, device=device)


def train_reinforce_baseline(
    env_id: str,
    episodes: int,
    seed: int,
    gamma: float,
    actor_lr: float,
    critic_lr: float,
    hidden_size: int,
    max_steps: int,
    device: torch.device,
    normalize_returns: bool = True,
) -> List[float]:
    """Train REINFORCE + baseline and return reward-per-episode history."""

    _set_seed(seed)

    env = gym.make(env_id)
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)

    obs_dim = int(np.array(obs).shape[0])
    action_dim = int(np.prod(env.action_space.shape))

    model_cfg = NetworkConfig(obs_dim=obs_dim, action_dim=action_dim, hidden_size=hidden_size)
    policy = PolicyNetwork(model_cfg).to(device)
    value_net = ValueNetwork(model_cfg).to(device)

    actor_optimizer = torch.optim.Adam(policy.parameters(), lr=actor_lr)
    critic_optimizer = torch.optim.Adam(value_net.parameters(), lr=critic_lr)

    action_low = torch.as_tensor(env.action_space.low, dtype=torch.float32, device=device)
    action_high = torch.as_tensor(env.action_space.high, dtype=torch.float32, device=device)

    episode_rewards: list[float] = []

    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)

        states: list[torch.Tensor] = []
        log_probs: list[torch.Tensor] = []
        rewards: list[float] = []

        for _ in range(max_steps):
            state_t = torch.as_tensor(state, dtype=torch.float32, device=device)
            action_t, log_prob_t, _ = policy.sample_action(state_t, action_low, action_high)

            next_state, reward, terminated, truncated, _ = env.step(action_t.detach().cpu().numpy())

            states.append(state_t)
            log_probs.append(log_prob_t)
            rewards.append(float(reward))

            state = next_state
            if terminated or truncated:
                break

        returns = _discounted_returns(rewards, gamma=gamma, device=device)
        if normalize_returns and returns.numel() > 1:
            returns = (returns - returns.mean()) / (returns.std(unbiased=False) + 1e-8)

        states_t = torch.stack(states)
        values = value_net(states_t)

        # Baseline subtraction: advantage estimates how much better/worse an action
        # was versus the expected return from that state.
        advantages = returns - values.detach()

        policy_loss = -(torch.stack(log_probs) * advantages).mean()
        value_loss = F.mse_loss(values, returns)

        actor_optimizer.zero_grad()
        policy_loss.backward()
        actor_optimizer.step()

        critic_optimizer.zero_grad()
        value_loss.backward()
        critic_optimizer.step()

        episode_rewards.append(float(np.sum(rewards)))

    env.close()
    return episode_rewards
