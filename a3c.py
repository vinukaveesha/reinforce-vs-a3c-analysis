"""A3C-style Advantage Actor-Critic (single-worker training loop).

This implementation uses one-step TD targets and updates every environment step:
    target = r + gamma * V(s')
    advantage = target - V(s)
Compared to Monte Carlo REINFORCE variants, this is typically faster/stabler
because it bootstraps from V(s') and updates online instead of waiting for full
episodes.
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


def train_a3c(
    env_id: str,
    episodes: int,
    seed: int,
    gamma: float,
    actor_lr: float,
    critic_lr: float,
    hidden_size: int,
    max_steps: int,
    device: torch.device,
    value_coef: float = 0.5,
    entropy_coef: float = 1e-3,
) -> List[float]:
    """Train A3C-style actor-critic with step-wise TD updates."""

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
        ep_reward = 0.0

        for _ in range(max_steps):
            state_t = torch.as_tensor(state, dtype=torch.float32, device=device)
            action_t, log_prob_t, entropy_t = policy.sample_action(state_t, action_low, action_high)
            value_t = value_net(state_t).squeeze(0)

            next_state, reward, terminated, truncated, _ = env.step(action_t.detach().cpu().numpy())
            done = terminated or truncated

            reward_t = torch.tensor(float(reward), dtype=torch.float32, device=device)
            with torch.no_grad():
                if done:
                    next_value_t = torch.tensor(0.0, dtype=torch.float32, device=device)
                else:
                    next_state_t = torch.as_tensor(next_state, dtype=torch.float32, device=device)
                    next_value_t = value_net(next_state_t).squeeze(0)

            target_t = reward_t + gamma * next_value_t
            advantage_t = target_t - value_t

            # Actor: maximize advantage-weighted log-probability.
            policy_loss = -(log_prob_t * advantage_t.detach())
            # Critic: regress V(s) toward one-step TD target.
            value_loss = F.mse_loss(value_t, target_t)

            actor_optimizer.zero_grad()
            (policy_loss - entropy_coef * entropy_t).backward()
            actor_optimizer.step()

            critic_optimizer.zero_grad()
            (value_coef * value_loss).backward()
            critic_optimizer.step()

            ep_reward += float(reward)
            state = next_state

            if done:
                break

        episode_rewards.append(ep_reward)

    env.close()
    return episode_rewards
