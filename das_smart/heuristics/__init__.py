"""Analytic preventive-maintenance baselines used in Das et al. 1999, §4.2.3.

Both heuristics produce a single threshold ``T``: at every decision epoch in
the multi-product env, maintain if machine age >= T, else continue. They
differ in the criterion they use to pick T:

- :func:`cor.cor_threshold` maximises the operational-availability ratio
  ``T / CT`` under a *minimal-repair* assumption (Gertsbakh 1976).
- :func:`ar.ar_threshold` minimises the renewal-reward expected-cost rate
  ``EC / CT`` (Barlow & Proschan-style age replacement).

Both return a float threshold; :class:`ThresholdPolicy` wraps either into a
drop-in policy that the evaluation harness can call with the env's obs.
"""
from __future__ import annotations

from .cor import cor_threshold, cor_value
from .ar import ar_threshold, ar_cost_rate
from .policy import ThresholdPolicy, PolicyEvalResult, evaluate_threshold_policy

__all__ = [
    "cor_threshold", "cor_value",
    "ar_threshold", "ar_cost_rate",
    "ThresholdPolicy", "PolicyEvalResult", "evaluate_threshold_policy",
]
