"""AR (Age Replacement) heuristic — Das et al. §4.2.3.

Definition (paper):

    The system is maintained when it reaches age T. If a failure occurs
    before T, it is repaired. Both repair and maintenance renew the
    machine (i.e., resets its age to zero). Let C_m and C_r denote the
    cost of maintenance and repair, respectively. Then the renewal cycle
    time CT is given as
        CT = ∫₀^T (x + T_r) f(x) dx + ∫_T^∞ (T + T_m) f(x) dx,
    where f(x) is the probability density function of the time to machine
    failure (X). The expected cost (EC) of a renewal cycle is given as
        EC = P(X > T) C_m + P(X < T) C_r.
    Then the average cost ρ, as per renewal reward theorem, is given as:
        ρ = EC / CT.
    Maintenance age T is selected by solving the constrained minimization
    problem  min ρ  subject to T > 0.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import optimize, stats


def ar_threshold(
    k_shape: float,
    mu_rate: float,
    mean_repair: float,
    mean_maint: float,
    cost_repair: float,
    cost_maint: float,
    *,
    bracket: Tuple[float, float] = (1.0, 5_000.0),
) -> float:
    """Return the age threshold T* that minimises the AR cost rate."""
    rv = stats.gamma(a=k_shape, scale=1.0 / mu_rate)
    rho_inf = lambda T: 1e9   # placeholder; not used

    def cost_rate(T: float) -> float:
        if T <= 0:
            return 1e9
        F = float(rv.cdf(T))
        # E[X | X < T] * P(X < T) = ∫_0^T x f(x) dx
        # We compute this via numeric integration of the survival fn:
        #   ∫_0^T x f(x) dx = T - ∫_0^T S(x) dx  (integration by parts) — but
        # easier just to use scipy: stats.gamma supplies expect with bounds.
        first_int = float(rv.expect(lambda x: x, lb=0, ub=T)) + mean_repair * F
        second_int = (T + mean_maint) * (1.0 - F)
        CT = first_int + second_int
        EC = (1.0 - F) * cost_maint + F * cost_repair
        return EC / max(CT, 1e-12)

    res = optimize.minimize_scalar(
        cost_rate, bounds=bracket, method="bounded",
        options={"xatol": 1e-3},
    )
    return float(res.x)


def ar_cost_rate(
    T: float,
    k_shape: float,
    mu_rate: float,
    mean_repair: float,
    mean_maint: float,
    cost_repair: float,
    cost_maint: float,
) -> float:
    """The AR cost rate ρ = EC/CT at threshold ``T``."""
    rv = stats.gamma(a=k_shape, scale=1.0 / mu_rate)
    F = float(rv.cdf(T))
    first_int = float(rv.expect(lambda x: x, lb=0, ub=T)) + mean_repair * F
    second_int = (T + mean_maint) * (1.0 - F)
    CT = first_int + second_int
    EC = (1.0 - F) * cost_maint + F * cost_repair
    return EC / max(CT, 1e-12)
