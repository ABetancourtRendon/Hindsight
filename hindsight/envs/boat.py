"""Boat in a hidden current.

A top-down boat is driven by a commanded through-water velocity (the action)
while a hidden current (the disturbance) pushes it. Action and disturbance
enter as separate forces, so their interaction is second-order in the step
length: under a uniform current the counterfactual is nearly exact.
"""
from __future__ import annotations


class BoatEnv:
    """Boat environment following ``hindsight.envs.CounterfactualEnv``."""

    def __init__(self, **kwargs):
        raise NotImplementedError("skeleton: not implemented yet")
