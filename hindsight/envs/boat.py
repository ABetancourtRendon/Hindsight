"""Boat in a hidden current.

A top-down boat is driven by a commanded through-water velocity (the action)
while a hidden current (the disturbance) pushes it. With the default settings
the two simply add: the outcome is the source position plus the command
displacement plus the current, so the difference between two actions does not
depend on the current and the counterfactual is exact in the simulator. A
hidden motor gain (``gain_range``) makes the fault multiplicative and breaks
that additivity.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw

BOAT_FILL = (240, 120, 30)
BOAT_EDGE = (30, 30, 30)
BOAT_RADIUS = 0.036  # in domain units; 8 px in a 224 px frame
DOCK = (110, 78, 46)
BUOYS = {  # colour: position in the unit square
    (205, 45, 45): (0.15, 0.20),
    (45, 170, 90): (0.85, 0.80),
    (235, 200, 50): (0.20, 0.85),
}
BUOY_RADIUS = 0.027


@dataclass(frozen=True)
class BoatConfig:
    """World and rendering parameters. Positions are in the unit square."""

    frame_size: int = 224
    command_speed: float = 0.15  # displacement per step for a full command on one axis
    current_speed: float = 0.15  # the hidden current is drawn in [-current_speed, current_speed]^2
    gain_range: tuple[float, float] = (1.0, 1.0)  # hidden motor gain; (1, 1) is no fault
    start_margin: float = 0.3  # source positions are drawn in [margin, 1 - margin]^2
    supersample: int = 2  # the scene is rendered at this multiple and box-filtered down


class BoatEnv(gym.Env):
    """Boat environment following ``hindsight.envs.CounterfactualEnv``.

    ``info["state"]`` is the boat position ``(x, y)`` in the unit square and
    ``info["disturbance"]`` is ``(current_x, current_y, gain)``. The
    disturbance is ground truth for evaluation; the SDK never shows it to a
    model. ``reset(options={"state": s})`` starts from position ``s`` with a
    fresh disturbance, which is how paired rollouts re-draw the disturbance.
    The reward is always 0: the boat has no task of its own.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: BoatConfig | None = None, max_steps: int = 1):
        super().__init__()
        self.cfg = config or BoatConfig()
        reach = self.cfg.command_speed * max(self.cfg.gain_range) + self.cfg.current_speed
        if reach > self.cfg.start_margin:
            raise ValueError(
                "command_speed * max(gain_range) + current_speed must not exceed start_margin, "
                "otherwise the boat can leave the unit square"
            )
        self._max_steps = max_steps
        size = self.cfg.frame_size
        self.observation_space = gym.spaces.Box(0, 255, shape=(size, size, 3), dtype=np.uint8)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self._scene = self._build_scene()
        self._pos = np.zeros(2)
        self._current = np.zeros(2)
        self._gain = 1.0
        self._t = 0

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        options = dict(options or {})
        margin = self.cfg.start_margin
        self._pos = (
            np.asarray(options["state"], dtype=np.float64).copy()
            if "state" in options
            else self.np_random.uniform(margin, 1.0 - margin, size=2)
        )
        # The disturbance is drawn on every reset, including forced states.
        limit = self.cfg.current_speed
        self._current = self.np_random.uniform(-limit, limit, size=2)
        self._gain = float(self.np_random.uniform(*self.cfg.gain_range))
        self._t = 0
        return self._render(), self._info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        action = np.asarray(action, dtype=np.float64)
        if not np.all(np.isfinite(action)):
            raise ValueError("the action must be finite; a NaN or Inf reached the environment")
        action = np.clip(action, -1.0, 1.0)
        # One action: the commanded velocity through the water, scaled by the motor gain, plus the current.
        self._pos = self._pos + self.cfg.command_speed * self._gain * action + self._current
        self._t += 1
        return self._render(), 0.0, self._t >= self._max_steps, False, self._info()

    def snapshot(self) -> dict:
        return {
            "pos": self._pos.copy(),
            "current": self._current.copy(),
            "gain": self._gain,
            "t": self._t,
            "rng": copy.deepcopy(self.np_random.bit_generator.state),
        }

    def restore(self, state: dict) -> None:
        self._pos = state["pos"].copy()
        self._current = state["current"].copy()
        self._gain = state["gain"]
        self._t = state["t"]
        self.np_random.bit_generator.state = copy.deepcopy(state["rng"])

    def _info(self) -> dict:
        return {
            "state": self._pos.copy(),
            "disturbance": np.array([self._current[0], self._current[1], self._gain]),
        }

    @staticmethod
    def _circle(x: float, y: float, radius: float, size: int) -> tuple[float, float, float, float]:
        col, row = x * size, (1.0 - y) * size
        r = radius * size
        return (col - r, row - r, col + r, row + r)

    def _build_scene(self) -> Image.Image:
        """Static background at supersampled resolution: depth-shaded water, a dock and three buoys."""
        size = self.cfg.frame_size * self.cfg.supersample
        u = (np.arange(size) + 0.5) / size  # column index -> x
        v = 1.0 - u  # row index -> y
        water = np.empty((size, size, 3), dtype=np.uint8)
        water[..., 0] = (14 + 44 * u)[None, :]
        water[..., 1] = (70 + 60 * v)[:, None]
        water[..., 2] = (150 - 30 * u)[None, :]
        scene = Image.fromarray(water)
        draw = ImageDraw.Draw(scene)
        draw.rectangle((0, 0.40 * size, 0.05 * size, 0.60 * size), fill=DOCK)
        for colour, (x, y) in BUOYS.items():
            draw.ellipse(self._circle(x, y, BUOY_RADIUS, size), fill=colour)
        return scene

    def _render(self) -> np.ndarray:
        """Current frame: the static scene with the boat drawn on top, box-filtered to frame size."""
        size = self._scene.width
        img = self._scene.copy()
        ImageDraw.Draw(img).ellipse(
            self._circle(self._pos[0], self._pos[1], BOAT_RADIUS, size),
            fill=BOAT_FILL,
            outline=BOAT_EDGE,
            width=max(1, round(0.009 * size)),
        )
        return np.array(img.resize((self.cfg.frame_size, self.cfg.frame_size), Image.BOX))
