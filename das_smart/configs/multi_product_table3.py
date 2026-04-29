"""Ten multi-product preventive-maintenance systems from Das et al. 1999, Table 3.

Tables 3 and 4 (page 570 of the paper) parametrise the 10 multi-product
problem instances used in Section 4.2's "expanded problem" study. All 10
share the per-product parameters of Table 4 and only differ in:
  - mean time-to-failure  (system 1 vs the rest),
  - maintenance time      Uniform(a, b),
  - cost of maintenance.

Repair cost is fixed at $5,000 across all 10 systems.

Paper-reported "expected" Table 5 numbers (the outcome of training SMART
plus running COR and AR analytically) are stored in TABLE3_PAPER for use
by reproduction harnesses.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from das_smart.envs.multi_product import MultiProductParams


# ---------------------------------------------------------------------------
# Table 4 — per-product parameters (shared across all 10 systems)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProductParams:
    """One row of Table 4. ``lam`` follows the paper's "8/k" form."""
    product_id: int
    d: float           # production-time Gamma shape
    lam: float         # production-time Gamma rate
    gamma: float       # Poisson demand rate (paper writes 1/gamma)
    S: int             # buffer size (the paper's S_i)
    reward: float      # unit reward per satisfied demand


TABLE4_PRODUCTS: Tuple[ProductParams, ...] = (
    ProductParams(product_id=1, d=8.0, lam=8/1, gamma=1/6,  S=30, reward=9),
    ProductParams(product_id=2, d=8.0, lam=8/2, gamma=1/9,  S=20, reward=7),
    ProductParams(product_id=3, d=8.0, lam=8/3, gamma=1/21, S=15, reward=16),
    ProductParams(product_id=4, d=8.0, lam=8/4, gamma=1/26, S=15, reward=20),
    ProductParams(product_id=5, d=8.0, lam=8/5, gamma=1/30, S=10, reward=25),
)


# ---------------------------------------------------------------------------
# Table 3 — system-level parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MultiProductSystem:
    """One row of Table 3."""
    system_id: int
    k: float           # time-to-failure shape
    mu: float          # time-to-failure rate (mean = k / mu)
    r: float           # repair shape
    delta: float       # repair rate (mean repair = r / delta)
    a: float           # maintenance Uniform lower
    b: float           # maintenance Uniform upper
    Cm: float          # cost of preventive maintenance
    # Repair cost is fixed at $5,000 (note under Table 3).
    Cr: float = 5000.0

    @property
    def mean_time_to_failure(self) -> float:
        return self.k / self.mu

    @property
    def mean_repair_time(self) -> float:
        return self.r / self.delta

    @property
    def mean_maintenance_time(self) -> float:
        return 0.5 * (self.a + self.b)


TABLE3_SYSTEMS: Dict[int, MultiProductSystem] = {
    1:  MultiProductSystem(system_id=1,  k=6, mu=0.02, r=2, delta=0.04,
                           a=20, b=40, Cm=500),
    2:  MultiProductSystem(system_id=2,  k=6, mu=0.02, r=2, delta=0.04,
                           a=10, b=30, Cm=500),
    3:  MultiProductSystem(system_id=3,  k=6, mu=0.02, r=2, delta=0.04,
                           a=10, b=30, Cm=550),
    4:  MultiProductSystem(system_id=4,  k=6, mu=0.02, r=2, delta=0.04,
                           a=10, b=30, Cm=600),
    5:  MultiProductSystem(system_id=5,  k=6, mu=0.02, r=2, delta=0.04,
                           a=10, b=30, Cm=650),
    6:  MultiProductSystem(system_id=6,  k=6, mu=0.02, r=2, delta=0.04,
                           a=10, b=30, Cm=750),
    7:  MultiProductSystem(system_id=7,  k=6, mu=0.02, r=2, delta=0.04,
                           a=10, b=30, Cm=800),
    8:  MultiProductSystem(system_id=8,  k=6, mu=0.02, r=2, delta=0.04,
                           a=10, b=30, Cm=900),
    9:  MultiProductSystem(system_id=9,  k=6, mu=0.02, r=2, delta=0.04,
                           a=10, b=30, Cm=1100),
    10: MultiProductSystem(system_id=10, k=6, mu=0.02, r=2, delta=0.04,
                           a=10, b=30, Cm=1200),
}


# ---------------------------------------------------------------------------
# Table 5 — paper-reported average reward rates for COR / AR / SMART
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PaperTable5Row:
    cor: float
    ar: float
    smart: float


TABLE5_PAPER: Dict[int, PaperTable5Row] = {
    1:  PaperTable5Row(cor=-0.31, ar=+0.16, smart=+0.28),
    2:  PaperTable5Row(cor=+0.09, ar=+0.22, smart=+0.35),
    3:  PaperTable5Row(cor=-0.20, ar=-0.06, smart=-0.03),
    4:  PaperTable5Row(cor=-0.45, ar=-0.35, smart=-0.26),
    5:  PaperTable5Row(cor=-0.70, ar=-0.61, smart=-0.45),
    6:  PaperTable5Row(cor=-1.20, ar=-1.14, smart=-0.95),
    7:  PaperTable5Row(cor=-1.50, ar=-1.37, smart=-1.20),
    8:  PaperTable5Row(cor=-2.00, ar=-1.90, smart=-1.70),
    9:  PaperTable5Row(cor=-3.00, ar=-2.70, smart=-2.50),
    10: PaperTable5Row(cor=-3.70, ar=-3.50, smart=-2.90),
}


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def build_params(system_id: int, s_i=None, renewal_on_repair: bool = True) -> MultiProductParams:
    """Turn a Table 3 row plus Table 4 product parameters into env params.

    Args:
        system_id: key into TABLE3_SYSTEMS.
        s_i: optional override for the per-product (s_i) thresholds.  If
            None (default), the env falls back to ``S_i - 1`` for each
            product.  Pass a sequence of 5 integers to sweep s_i values
            for the TODO-3 gap analysis.
        renewal_on_repair: passed through to MultiProductParams.  Set to
            False to simulate COR's minimal-repair convention.
    """
    sys = TABLE3_SYSTEMS[system_id]
    return MultiProductParams(
        n_products=len(TABLE4_PRODUCTS),
        gammas=tuple(p.gamma for p in TABLE4_PRODUCTS),
        d_i=tuple(p.d for p in TABLE4_PRODUCTS),
        lam_i=tuple(p.lam for p in TABLE4_PRODUCTS),
        S_i=tuple(p.S for p in TABLE4_PRODUCTS),
        s_i=s_i,
        rewards=tuple(p.reward for p in TABLE4_PRODUCTS),
        k=sys.k, mu=sys.mu,
        r=sys.r, delta=sys.delta,
        a=sys.a, b=sys.b,
        Cr=sys.Cr, Cm=sys.Cm,
        renewal_on_repair=renewal_on_repair,
    )


def list_system_ids() -> List[int]:
    return sorted(TABLE3_SYSTEMS)
