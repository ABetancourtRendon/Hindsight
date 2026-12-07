"""Diagnose the embedding cache: are dataset frames byte-identical, and what do their rows hold?

Reads frames, next_frames and the cache only. Usage:
    .venv/bin/python scripts/diagnose_embedding_cache.py [dataset_dir]
"""
from __future__ import annotations

import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
dataset_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "data" / "boat_n2000_seed0"
frames = np.load(dataset_dir / "frames.npy", mmap_mode="r")
next_frames = np.load(dataset_dir / "next_frames.npy", mmap_mode="r")
embeddings = np.load(dataset_dir / "embeddings_dinov2-s.npy")
n = len(frames)
print("frames", frames.shape, "next_frames", next_frames.shape, "embeddings", embeddings.shape, embeddings.dtype)

groups: dict[bytes, list[int]] = defaultdict(list)
for row in range(2 * n):
    frame = frames[row] if row < n else next_frames[row - n]
    digest = hashlib.blake2b(np.ascontiguousarray(frame).tobytes(), digest_size=16).digest()
    groups[digest].append(row)
duplicates = {digest: rows for digest, rows in groups.items() if len(rows) > 1}
print("distinct pictures", len(groups), "of", 2 * n, "| groups with repeats", len(duplicates))
kinds = defaultdict(int)
for rows in duplicates.values():
    kinds[("source" if rows[0] < n else "outcome", "source" if rows[1] < n else "outcome")] += 1
print("repeat kinds (first row, second row):", dict(kinds))
worst = 0.0
exact = 0
for rows in duplicates.values():
    block = embeddings[rows]
    worst = max(worst, float(np.abs(block - block[0]).max(axis=0).max()))
    exact += int(np.all(block == block[0]))
print("groups whose rows hold bitwise identical embeddings:", exact, "of", len(duplicates))
print("max abs difference between the embeddings of one picture:", worst)
for rows in list(duplicates.values())[:8]:
    print("  rows", rows, "episodes", [r % n for r in rows])
