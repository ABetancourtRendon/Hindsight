"""Shared harness for the audit tests: one boat world, exercised from every side."""
from __future__ import annotations

import numpy as np

from hindsight.envs.boat import BoatConfig, BoatEnv


class BoatHarness:
    """Small wrappers so each audit test reads like the property it checks."""

    def __init__(self):
        self.config = BoatConfig()

    def fresh_env(self) -> BoatEnv:
        env = BoatEnv(self.config, max_steps=1)
        env.reset(seed=0)
        return env

    def step_once(self, action: np.ndarray):
        env = self.fresh_env()
        outcome, _, _, _, info = env.step(action)
        return outcome, outcome, info

    def invalid_config_env(self) -> BoatEnv:
        # command 0.3 + current 0.2 exceeds start_margin 0.3: the boat can escape the arena
        return BoatEnv(BoatConfig(command_speed=0.3, current_speed=0.2), max_steps=1)

    def snapshot_replay(self):
        env = self.fresh_env()
        env.step(np.array([0.4, -0.7]))
        saved = env.snapshot()
        outcome_first, info_first = env._render(), env._info()
        restored = BoatEnv(self.config, max_steps=1)
        restored.restore(saved)
        return np.concatenate([info_first["state"], info_first["disturbance"]]), np.concatenate(
            [restored._info()["state"], restored._info()["disturbance"]]
        )

    def disturbance_bounds(self, n: int = 100):
        currents, gains = [], []
        env = BoatEnv(self.config, max_steps=1)
        for seed in range(n):
            _, info = env.reset(seed=seed)
            disturbance = np.asarray(info["disturbance"], dtype=np.float64)
            currents.append(disturbance[:2])
            gains.append(disturbance[2])
        return np.asarray(currents), np.asarray(gains)
