"""Neural network definitions shared by all training methods.

This file keeps model definitions in one place so all methods use the same
architecture for a fair comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.distributions import Normal


@dataclass
class NetworkConfig:
    obs_dim: int
    action_dim: int
    hidden_size: int = 128


class PolicyNetwork(nn.Module):
    """Gaussian policy for continuous-control environments.

    The actor outputs a mean action. A trainable log standard deviation defines
    exploration noise for sampling from a Normal distribution.
    """

    def __init__(self, cfg: NetworkConfig) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(cfg.obs_dim, cfg.hidden_size),
            nn.Tanh(),
            nn.Linear(cfg.hidden_size, cfg.hidden_size),
            nn.Tanh(),
        )
        self.mean_head = nn.Linear(cfg.hidden_size, cfg.action_dim)
        self.log_std = nn.Parameter(torch.zeros(cfg.action_dim))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        features = self.backbone(obs)
        mean = self.mean_head(features)
        # Clamp for numerical stability when exponentiating.
        log_std = self.log_std.clamp(-20.0, 2.0)
        std = torch.exp(log_std).expand_as(mean)
        return mean, std

    def get_distribution(self, obs: torch.Tensor) -> Normal:
        mean, std = self.forward(obs)
        return Normal(mean, std)

    def sample_action(
        self,
        obs: torch.Tensor,
        action_low: torch.Tensor,
        action_high: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.get_distribution(obs)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        clipped_action = torch.max(torch.min(action, action_high), action_low)
        return clipped_action.squeeze(0), log_prob.squeeze(0), entropy.squeeze(0)


class ValueNetwork(nn.Module):
    """State-value estimator V(s)."""

    def __init__(self, cfg: NetworkConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.obs_dim, cfg.hidden_size),
            nn.Tanh(),
            nn.Linear(cfg.hidden_size, cfg.hidden_size),
            nn.Tanh(),
            nn.Linear(cfg.hidden_size, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        return self.net(obs).squeeze(-1)
