"""Frozen encoder wrappers. Encoders are public checkpoints and are never fine-tuned."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EncoderSpec:
    repo_id: str  # Hugging Face checkpoint
    dim: int  # embedding size
    token: str  # which token forms the embedding


ENCODERS = {
    "dinov2-s": EncoderSpec("facebook/dinov2-small", dim=384, token="cls"),
}


class FrozenEncoder:
    """A frozen encoder in eval mode. ``encode`` runs without gradients."""

    dim: int

    def __init__(self, name: str = "dinov2-s", device: str = "cpu"):
        raise NotImplementedError("skeleton: not implemented yet")

    def encode(self, frames: np.ndarray, batch_size: int = 16) -> np.ndarray:
        """Embed ``(N, H, W, 3)`` uint8 frames as ``(N, dim)`` float32, ``batch_size`` at a time."""
        raise NotImplementedError("skeleton: not implemented yet")


def get_encoder(name: str = "dinov2-s", device: str = "cpu") -> FrozenEncoder:
    raise NotImplementedError("skeleton: not implemented yet")
