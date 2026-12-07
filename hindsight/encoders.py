"""Frozen encoder wrappers. Encoders are public checkpoints and are never fine-tuned."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ENCODER_INPUT_SIZE = 224


@dataclass(frozen=True)
class EncoderSpec:
    repo_id: str  # Hugging Face checkpoint
    dim: int  # embedding size
    token: str  # which token forms the embedding


ENCODERS = {
    "dinov2-s": EncoderSpec("facebook/dinov2-small", dim=384, token="cls"),
}


def normalize_frames(frames: np.ndarray) -> np.ndarray:
    """(N, H, W, 3) uint8 -> (N, 3, H, W) float32, ImageNet-normalized."""
    x = frames.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


class FrozenEncoder:
    """A frozen encoder in eval mode. ``encode`` runs without gradients.

    The checkpoint is downloaded on first use, into the Hugging Face cache
    (the ``HF_HOME`` variable relocates it), and stays loaded afterwards.
    """

    def __init__(self, name: str = "dinov2-s", device: str = "cpu"):
        if name not in ENCODERS:
            raise KeyError(f"unknown encoder {name!r}; choose one of {sorted(ENCODERS)}")
        self.name = name
        self.spec = ENCODERS[name]
        self.device = device
        self._model = None

    @property
    def dim(self) -> int:
        return self.spec.dim

    def _load(self):
        if self._model is None:
            import torch  # imported here so that the package loads without torch
            from transformers import AutoModel

            self._model = AutoModel.from_pretrained(self.spec.repo_id).to(self.device)
            self._model.eval().requires_grad_(False)
        return self._model

    def encode(self, frames: np.ndarray, batch_size: int = 16) -> np.ndarray:
        """Embed ``(N, H, W, 3)`` uint8 frames as ``(N, dim)`` float32, ``batch_size`` at a time.

        Frames of another size than the encoder expects are resized with
        bilinear interpolation.
        """
        import torch

        frames = np.asarray(frames)
        if frames.ndim == 3:
            frames = frames[None]
        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
            raise ValueError("frames must have shape (N, H, W, 3) and dtype uint8")
        model = self._load()
        embeddings = np.empty((len(frames), self.dim), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(frames), batch_size):
                x = torch.from_numpy(normalize_frames(frames[start : start + batch_size]))
                x = x.to(self.device)
                if x.shape[-2:] != (ENCODER_INPUT_SIZE, ENCODER_INPUT_SIZE):
                    x = torch.nn.functional.interpolate(
                        x,
                        size=(ENCODER_INPUT_SIZE, ENCODER_INPUT_SIZE),
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    )
                out = model(x)
                hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                embeddings[start : start + len(x)] = hidden[:, 0].float().cpu().numpy()
        return embeddings


def get_encoder(name: str = "dinov2-s", device: str = "cpu") -> FrozenEncoder:
    return FrozenEncoder(name, device)
