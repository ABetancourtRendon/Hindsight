"""One-command verification of the Task 1 checks.

Usage:
    .venv/bin/python -m hindsight.verify

Prints one line per check with the measured value, then ``RESULT PASS`` or
``RESULT FAIL``. The exit code is non-zero if any check fails. A check that
cannot run prints ``SKIP`` with the reason; it is never reported as a pass.
The full measurements stay in ``scripts/``; this is a fast gate.

Nothing here reads or prints a credential.
"""
from __future__ import annotations

import importlib
import importlib.abc
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

PUBLIC_API = ["fit_predictor", "counterfactual", "hindsight_plan"]
CANONICAL_REMOTE = "https://github.com/ABetancourtRendon/Hindsight.git"
ENCODER_REPO = "facebook/dinov2-small"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _is_torch(name: str) -> bool:
    return name == "torch" or name.startswith("torch.")


def _is_affected(name: str) -> bool:
    return _is_torch(name) or name == "hindsight" or name.startswith("hindsight.")


class _BlockTorch(importlib.abc.MetaPathFinder):
    """Same device as tests/test_import_smoke.py: torch cannot be imported while it is installed."""

    def find_spec(self, name, path=None, target=None):
        if _is_torch(name):
            raise ImportError("torch is blocked for this check")
        return None


def check_import_without_torch() -> tuple[str, str]:
    """The public API imports while torch cannot be imported."""
    saved = {name: module for name, module in sys.modules.items() if _is_affected(name)}
    for name in saved:
        del sys.modules[name]
    blocker = _BlockTorch()
    sys.meta_path.insert(0, blocker)
    try:
        hindsight = importlib.import_module("hindsight")
        names = list(hindsight.__all__)
        not_callable = [name for name in names if not callable(getattr(hindsight, name, None))]
        leaked = [name for name in sys.modules if _is_torch(name)]
    finally:
        sys.meta_path.remove(blocker)
        for name in [name for name in sys.modules if _is_affected(name)]:
            del sys.modules[name]
        sys.modules.update(saved)
    if names == PUBLIC_API and not not_callable and not leaked:
        return PASS, f"{len(names)} public functions imported with torch blocked ({', '.join(names)})"
    return FAIL, f"__all__ = {names}, not callable = {not_callable}, torch modules loaded = {len(leaked)}"


def _encoder_cache() -> Path:
    return Path(os.environ.get("HF_HOME") or PROJECT_ROOT / "data" / "hf_cache")


def check_encoder_smoke() -> tuple[str, str]:
    """DINOv2-S embeds one frame to [1, 384], from the cached checkpoint only."""
    cache = _encoder_cache()
    if not cache.is_dir():
        return SKIP, f"no checkpoint cache at {cache}; scripts/check_encoder.py downloads it once"
    try:
        import torch
        from transformers import AutoModel
    except ImportError as error:
        return SKIP, f"torch or transformers is not installed ({error})"
    import transformers

    transformers.logging.disable_progress_bar()  # the gate prints one line per check and nothing else
    frame = np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    pixels = (frame.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    x = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1)[None]))
    try:
        model = AutoModel.from_pretrained(ENCODER_REPO).eval().requires_grad_(False)
    except Exception as error:  # the cache exists but cannot be used offline
        return FAIL, f"the cached checkpoint could not be loaded offline ({type(error).__name__})"
    start = time.perf_counter()
    with torch.inference_mode():
        embedding = model(x).last_hidden_state[:, 0]
    shape = list(embedding.shape)
    if shape == [1, 384] and bool(torch.isfinite(embedding).all()):
        seconds = time.perf_counter() - start
        return PASS, f"embedding {shape} from one 224x224 frame in {seconds:.3f} s (cached checkpoint)"
    return FAIL, f"embedding shape {shape}, expected [1, 384]"


def check_predictor_timing(steps: int = 10) -> tuple[str, str]:
    """The width-1024 training step stays below 1000 ms (batch 64, one frame token)."""
    try:
        import torch
        from torch import nn
    except ImportError as error:
        return SKIP, f"torch is not installed ({error})"

    class DisplacementPredictor(nn.Module):
        """The spec architecture, as scripts/time_predictor.py times it: two self-attention blocks."""

        def __init__(self, width: int = 1024, n_blocks: int = 2):
            super().__init__()
            self.frame_proj = nn.Linear(384, width)
            self.action_proj = nn.Linear(4, width)
            self.type_emb = nn.Parameter(torch.zeros(3, width))  # frame, past action, query action
            self.pos_emb = nn.Parameter(torch.zeros(4, width))
            self.blocks = nn.ModuleList(
                nn.TransformerEncoderLayer(
                    d_model=width,
                    nhead=width // 64,
                    dim_feedforward=4 * width,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(n_blocks)
            )
            self.norm = nn.LayerNorm(width)
            self.head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 384))

        def forward(self, frames, query_action):
            tokens = [self.frame_proj(frames[:, i]) + self.type_emb[0] + self.pos_emb[i] for i in range(frames.shape[1])]
            tokens.append(self.action_proj(query_action) + self.type_emb[2] + self.pos_emb[3])
            hidden = torch.stack(tokens, dim=1)
            for block in self.blocks:
                hidden = block(hidden)
            return self.head(self.norm(hidden[:, -1]))

    torch.manual_seed(0)
    model = DisplacementPredictor()
    frames = torch.randn(64, 1, 384)
    action = torch.randn(64, 4)
    target = torch.randn(64, 384)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)

    def train_step():
        optimizer.zero_grad(set_to_none=True)
        loss = ((model(frames, action) - target) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    for _ in range(3):
        train_step()
    times = []
    for _ in range(steps):
        start = time.perf_counter()
        train_step()
        times.append(time.perf_counter() - start)
    milliseconds = 1e3 * sum(times) / len(times)
    verdict = PASS if milliseconds < 1000 else FAIL
    return verdict, f"{milliseconds:.1f} ms per training step, mean of {steps} (width 1024, batch 64, k = 1, fp32; limit 1000)"


def check_boat_rho() -> tuple[str, str]:
    """rho is 0 for the additive boat and above 0.1 with a multiplicative motor fault."""
    try:
        from hindsight.diagnostics import estimate_rho
        from hindsight.envs.boat import BoatConfig, BoatEnv

        uniform = estimate_rho(BoatEnv(), n_events=60, n_repeats=4)
        fault = estimate_rho(BoatEnv(BoatConfig(gain_range=(0.0, 1.0))), n_events=60, n_repeats=4)
    except (ImportError, NotImplementedError) as error:
        return SKIP, f"the boat environment and estimate_rho are not implemented on this branch ({error})"
    detail = (
        f"rho = {uniform['rho']:.1e} for the default env (limit 1e-20), "
        f"rho = {fault['rho']:.3f} for the motor fault (limit 0.1)"
    )
    return (PASS if uniform["rho"] < 1e-20 and fault["rho"] > 0.1 else FAIL), detail


def _remote_has_credentials(url: str) -> bool:
    """True when a remote URL carries a user name or a password. The URL itself is never printed."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return True
    return parts.username is not None or parts.password is not None


def check_git_hygiene() -> tuple[str, str]:
    """Clean working tree, canonical origin, and no credentials in the remote URL."""

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(PROJECT_ROOT), *args], capture_output=True, text=True)

    if git("rev-parse", "--is-inside-work-tree").returncode != 0:
        return SKIP, f"{PROJECT_ROOT} is not a git checkout"
    problems = []
    if git("status", "--porcelain").stdout.strip():
        problems.append("the working tree has uncommitted changes")
    remote = git("remote", "get-url", "origin")
    url = remote.stdout.strip()
    if remote.returncode != 0 or not url:
        problems.append("remote origin is not configured")
    elif _remote_has_credentials(url):
        problems.append("the remote URL contains credentials")
    elif url != CANONICAL_REMOTE:
        problems.append("remote origin is not the canonical URL")
    if problems:
        return FAIL, "; ".join(problems)
    return PASS, "clean working tree, origin is the canonical URL and carries no credentials"


CHECKS = [
    ("import_without_torch", check_import_without_torch),
    ("encoder_smoke", check_encoder_smoke),
    ("predictor_timing", check_predictor_timing),
    ("boat_rho", check_boat_rho),
    ("git_hygiene", check_git_hygiene),
]


def main() -> int:
    # The gate never downloads a checkpoint: it uses the cache where it is, or skips.
    os.environ.setdefault("HF_HOME", str(_encoder_cache()))
    os.environ["HF_HUB_OFFLINE"] = "1"
    statuses = {}
    for name, check in CHECKS:
        try:
            status, detail = check()
        except Exception as error:  # a check that crashes has failed; it never counts as a pass
            status, detail = FAIL, f"{type(error).__name__}: {error}"
        statuses[name] = status
        print(f"{name}  {status}  {detail}")
    skipped = [name for name, status in statuses.items() if status == SKIP]
    failed = [name for name, status in statuses.items() if status == FAIL]
    if failed:
        print(f"RESULT FAIL ({len(failed)} of {len(statuses)} failed)")
        return 1
    suffix = f" ({', '.join(skipped)} skipped)" if skipped else ""
    print(f"RESULT PASS ({len(statuses) - len(skipped)} of {len(statuses)} passed){suffix}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
