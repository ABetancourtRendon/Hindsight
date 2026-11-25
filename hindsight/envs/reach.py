"""2D reaching arm.

Torques (the action) and an external load (the disturbance) add in joint
space. Joint angles are the primary gate coordinates (counterfactual R2
target 0.85); the end-effector position is a nonlinear readout and the
secondary target (0.75).
"""
from __future__ import annotations


class ReachEnv:
    """Reaching-arm environment following ``hindsight.envs.CounterfactualEnv``."""

    def __init__(self, **kwargs):
        raise NotImplementedError("skeleton: not implemented yet")
