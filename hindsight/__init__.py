"""hindsight: the counterfactual layer for world models.

A world model trained on factual transitions alone cannot answer "what if I
had taken another action, under the disturbance that actually occurred?".
The four public functions wrap such a model:

- ``fit_predictor``: train the factual predictor and readout on factual data only.
- ``counterfactual``: reuse the observed outcome and swap in the action contrast.
- ``hindsight_plan``: search for the action that would have reached a goal.
- ``diagnose``: estimate the interaction ratio rho, which says where reuse is valid.
"""
from .counterfactual import counterfactual
from .diagnostics import diagnose
from .planning import hindsight_plan
from .predictor import fit_predictor

__all__ = ["fit_predictor", "counterfactual", "hindsight_plan", "diagnose"]
__version__ = "0.0.1"
