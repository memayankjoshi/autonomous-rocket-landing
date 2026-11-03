"""Policy architectures and configuration utilities for Rocket Landing."""

from __future__ import annotations
from typing import Any, Dict, List, Optional
import torch as th
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class RocketFeaturesExtractor(BaseFeaturesExtractor):
    """Custom feature extractor with optional LayerNorm for stable rocket state representation."""

    def __init__(self, observation_space: spaces.Box, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        in_dim = observation_space.shape[0]

        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.net(observations)


def build_policy_kwargs(
    net_arch: Optional[Dict[str, List[int]]] = None,
    activation_fn: str = "relu",
    use_custom_extractor: bool = False,
    features_dim: int = 128,
) -> Dict[str, Any]:
    """Construct policy_kwargs for Stable-Baselines3 PPO."""
    act_fn = nn.ReLU if activation_fn.lower() == "relu" else nn.Tanh

    if net_arch is None:
        net_arch = dict(pi=[128, 128], vf=[128, 128])

    policy_kwargs: Dict[str, Any] = {
        "net_arch": net_arch,
        "activation_fn": act_fn,
    }

    if use_custom_extractor:
        policy_kwargs["features_extractor_class"] = RocketFeaturesExtractor
        policy_kwargs["features_extractor_kwargs"] = {"features_dim": features_dim}

    return policy_kwargs

