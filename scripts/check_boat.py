"""Task 2 check: ground-truth rho of the boat variants, position ranges and renderer timings.

Usage:
    .venv/bin/python scripts/check_boat.py [--events 200] [--repeats 8]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from hindsight.diagnostics import estimate_rho
from hindsight.envs.boat import BoatConfig, BoatEnv

FAULT = (0.0, 1.0)  # motor gain drawn uniformly in [0, 1]
VARIANTS = {
    "uniform current (defaults)": BoatConfig(),
    "motor fault + default current": BoatConfig(gain_range=FAULT),
    "motor fault + weak current": BoatConfig(current_speed=0.03, gain_range=FAULT),
    "motor fault, no current": BoatConfig(current_speed=0.0, gain_range=FAULT),
}


def analytic_rho(config: BoatConfig) -> float:
    """rho of the boat with uniform random actions in [-1, 1]^2.

    The outcome is ``p + c * g * a + d`` with command scale ``c``, gain ``g``
    and current ``d``. For one event the action difference has squared norm
    ``c^2 g^2 ||a' - a||^2`` and the alternative outcome ``c^2 g^2 ||a'||^2``
    more than the current adds; the expectations over actions and events are
    ``E||a' - a||^2 = 4/3`` and ``E||a'||^2 = 2/3``.
    """
    scale = config.command_speed**2
    gain_variance = (config.gain_range[1] - config.gain_range[0]) ** 2 / 12.0
    numerator = scale * gain_variance * 4.0 / 3.0
    denominator = scale * gain_variance * 2.0 / 3.0 + 2.0 * config.current_speed**2 / 3.0
    return numerator / denominator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()

    rows = []
    for name, config in VARIANTS.items():
        report = estimate_rho(BoatEnv(config), n_events=args.events, n_repeats=args.repeats)
        rows.append(
            {
                "variant": name,
                "rho": report["rho"],
                "rho_se": report["rho_se"],
                "analytic": analytic_rho(config),
                "numerator": report["numerator"],
                "denominator": report["denominator"],
                "residual_reuse_valid": report["residual_reuse_valid"],
            }
        )

    env = BoatEnv()
    env.reset(seed=0)
    env.action_space.seed(0)
    starts, ends = [], []
    start = time.perf_counter()
    for _ in range(500):
        _, info = env.reset()
        _, _, _, _, next_info = env.step(env.action_space.sample())
        starts.append(info["state"])
        ends.append(next_info["state"])
    render_s = (time.perf_counter() - start) / 1000.0  # one reset and one step each render a frame

    print(
        json.dumps(
            {
                "rho_by_variant": rows,
                "position_min": np.minimum(starts, ends).min(axis=0).round(4).tolist(),
                "position_max": np.maximum(starts, ends).max(axis=0).round(4).tolist(),
                "episodes_sampled": 500,
                "render_ms_per_frame": round(1e3 * render_s, 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
