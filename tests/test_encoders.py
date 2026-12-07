"""The frozen encoder wrapper. The real checkpoint is used only when it is already cached."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hindsight.encoders import ENCODERS, FrozenEncoder, get_encoder, normalize_frames

CACHE = Path(__file__).resolve().parents[1] / "data" / "hf_cache"


def test_unknown_encoder_is_rejected():
    with pytest.raises(KeyError):
        FrozenEncoder("no-such-encoder")


def test_get_encoder_returns_the_frozen_wrapper():
    encoder = get_encoder("dinov2-s")
    assert encoder.dim == ENCODERS["dinov2-s"].dim == 384
    assert encoder._model is None  # nothing is loaded before the first call


def test_normalization_follows_the_imagenet_statistics():
    frames = np.full((1, 2, 2, 3), 255, dtype=np.uint8)
    normalized = normalize_frames(frames)
    assert normalized.shape == (1, 3, 2, 2) and normalized.dtype == np.float32
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    np.testing.assert_allclose(normalized[0, :, 0, 0], (1.0 - mean) / std)


def test_encode_embeds_frames_with_the_cached_checkpoint(monkeypatch):
    pytest.importorskip("torch")
    if not CACHE.exists():
        pytest.skip("the checkpoint is not cached; run scripts/setup_cpu.sh and a probe first")
    monkeypatch.setenv("HF_HOME", str(CACHE))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # a test never goes to the network
    frames = np.random.default_rng(0).integers(0, 256, (3, 224, 224, 3), dtype=np.uint8)
    embeddings = get_encoder("dinov2-s").encode(frames, batch_size=2)
    assert embeddings.shape == (3, 384) and embeddings.dtype == np.float32
    assert np.isfinite(embeddings).all()
    # The same frame gives the same embedding, different frames give different ones.
    again = get_encoder("dinov2-s").encode(frames[:1])
    np.testing.assert_allclose(again[0], embeddings[0], rtol=1e-5)
    assert not np.allclose(embeddings[0], embeddings[1])


def test_frames_must_be_uint8_images():
    # Rejected before anything is loaded, so no checkpoint is needed.
    encoder = get_encoder("dinov2-s")
    with pytest.raises(ValueError):
        encoder.encode(np.zeros((2, 224, 224), dtype=np.uint8))
    assert encoder._model is None
