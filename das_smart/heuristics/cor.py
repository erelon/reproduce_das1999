"""COR (Coefficient of Operational Readiness) heuristic — Das et al. §4.2.3.

Adopted from Gertsbakh (1976). Definition (paper):

    Let T be the operational time after which the system is preventively
    maintained. Then the expected number of failures k occurring over the
    interval T of operation time can be shown to not exceed F(T)/(1 - F(T)),
    where F(·) is the cumulative probability distribution of the time to
    failure of the machine. Define a maintenance cycle time as
        CT = T + k * T_r + T_m,
    where T_r and T_m are the mean time required for repair and
    maintenance respectively. Then the operational availability of the
    machine in a maintenance cycle is given as
        COR = T / CT.
    The value of T that maximizes COR is selected. An assumption made in
    this heuristic is that repairs carried out after failures are of
    minimal type (i.e., repairs do not change the age of the system).
    Only after maintenance (done after the machine has operated for a
    time T) is the system age reset to zero.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import optimize, stats


def cor_threshold(
    k_shape: float,
    mu_rate: float,
    mean_repair: float,
    mean_maint: float,
    *,
    bracket: Tuple[float, float] = (1.0, 5_000.0),
) -> float:
    """Return the age threshold T* that maximises the COR ratio.

    The time-to-failure distribution is Gamma(``k_shape``, rate=``mu_rate``).
    """
    rv = stats.gamma(a=k_shape, scale=1.0 / mu_rate)

    def neg_cor(T: float) -> float:
        if T <= 0:
            return 0.0
        F = float(rv.cdf(T))
        if F >= 1.0:
            return 0.0
        n_fail = F / (1.0 - F)
        CT = T + n_fail * mean_repair + mean_maint
        return -T / CT if CT > 0 else 0.0

    res = optimize.minimize_scalar(
        neg_cor, bounds=bracket, method="bounded",
        options={"xatol": 1e-3},
    )
    return float(res.x)


def cor_value(
    T: float,
    k_shape: float,
    mu_rate: float,
    mean_repair: float,
    mean_maint: float,
) -> float:
    """The COR ratio at threshold ``T``."""
    rv = stats.gamma(a=k_shape, scale=1.0 / mu_rate)
    F = float(rv.cdf(T))
    n_fail = F / max(1.0 - F, 1e-12)
    CT = T + n_fail * mean_repair + mean_maint
    return T / CT
