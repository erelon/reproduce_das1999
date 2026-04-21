"""Nine single-product preventive-maintenance systems from Das et al. 1999, Table 1.

Transcription of the table on page 568 of
Das, Gosavi, Mahadevan, Marchalleck (1999), *Solving Semi-Markov
Decision Problems Using Average Reward Reinforcement Learning*,
Management Science 45(4), 560-574.

Each system varies one or more of:
  - demand rate gamma,
  - time-to-failure Gamma(k, mu),
  - part-production-time Gamma(d, lam),
  - preventive-maintenance time Uniform(a, b),
  - repair time Gamma(r, delta).

Across all 9 systems, the inventory policy is (S, s) = (3, 2) and the
cost parameters are (Cd, Cr, Cm) = (1, 5, 2). These are stated in the
paragraph just above Table 1 of the paper.

Optimal average-reward values from the paper's Table 2 (obtained by
solving the exact SMDP model) are included in TABLE1_OPTIMAL so the
training harness can compare against them directly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from das_smart.envs.single_product import SingleProductParams


@dataclass(frozen=True)
class SingleProductSystem:
    """One row of Table 1, lifted straight from the paper.

    Notation is the paper's own: gamma = Poisson demand rate, (k, mu)
    are Gamma shape and rate for time-to-failure (mean = k/mu), and so
    on. The dataclass is intentionally parameter-only; turn it into an
    env by passing it to :func:`build_params`.
    """
    system_id: int
    gamma_demand: float    # Poisson rate (paper writes 1/gamma in the table header)
    k: float               # time-to-failure shape
    mu: float              # time-to-failure rate (mean TTF = k / mu)
    d: float               # part-production shape
    lam: float             # part-production rate (mean production = d / lam)
    a: float               # maintenance Uniform lower
    b: float               # maintenance Uniform upper
    r: float               # repair shape
    delta: float           # repair rate (mean repair = r / delta)
    # prod_count_cap is a tabular-RL nuisance parameter, not from the paper.
    # Systems 2 and 8 have much longer mean time-to-failure (1000 and 800
    # respectively, vs ~100 for the rest), so their production-count-
    # since-renewal can easily exceed 40. Cap 200 gives headroom.
    prod_count_cap: int = 40

    @property
    def mean_time_to_failure(self) -> float:
        return self.k / self.mu

    @property
    def mean_production_time(self) -> float:
        return self.d / self.lam

    @property
    def mean_repair_time(self) -> float:
        return self.r / self.delta

    @property
    def mean_maintenance_time(self) -> float:
        return 0.5 * (self.a + self.b)


# Inventory and cost parameters are shared across all 9 systems
# (paragraph above Table 1: "For each of the nine parameter sets ...
# the cost parameters considered were: Cd = $1, Cr = $5, Cm = $2.";
# and "S = 3, s = 2" inventory policy stated earlier in the section).
SHARED_INV = dict(S=3, s=2, inv_cap=3)
SHARED_COSTS = dict(Cd=1.0, Cr=5.0, Cm=2.0)


TABLE1_SYSTEMS: Dict[int, SingleProductSystem] = {
    1: SingleProductSystem(system_id=1, gamma_demand=1/10, k=8, mu=0.08,
                           d=8, lam=0.8, a=5,  b=20, r=2, delta=0.01),
    2: SingleProductSystem(system_id=2, gamma_demand=1/10, k=8, mu=0.008,
                           d=8, lam=0.8, a=5,  b=20, r=2, delta=0.01,
                           prod_count_cap=200),
    3: SingleProductSystem(system_id=3, gamma_demand=1/7,  k=8, mu=0.08,
                           d=8, lam=0.8, a=5,  b=20, r=2, delta=0.01),
    4: SingleProductSystem(system_id=4, gamma_demand=1/15, k=8, mu=0.08,
                           d=8, lam=0.8, a=5,  b=20, r=2, delta=0.01),
    5: SingleProductSystem(system_id=5, gamma_demand=1/15, k=8, mu=0.08,
                           d=8, lam=0.8, a=25, b=40, r=2, delta=0.01),
    6: SingleProductSystem(system_id=6, gamma_demand=1/15, k=8, mu=0.08,
                           d=8, lam=0.8, a=5,  b=20, r=2, delta=0.02),
    7: SingleProductSystem(system_id=7, gamma_demand=1/15, k=8, mu=0.08,
                           d=8, lam=0.8, a=5,  b=20, r=4, delta=0.02),
    8: SingleProductSystem(system_id=8, gamma_demand=1/15, k=8, mu=0.01,
                           d=8, lam=0.8, a=5,  b=20, r=4, delta=0.02,
                           prod_count_cap=200),
    9: SingleProductSystem(system_id=9, gamma_demand=1/20, k=8, mu=0.04,
                           d=8, lam=0.4, a=5,  b=20, r=4, delta=0.02),
}


# Paper Table 2: optimal average-reward rate from the exact SMDP model
# ("Optimal Average Reward" column), plus the SMART mean +/- 3*sd from
# the "RL Average Reward" column (40 runs, 1M time units each). Useful
# for programmatic comparison; not used by the env itself.
@dataclass(frozen=True)
class PaperTable2Row:
    optimal: float           # exact optimum
    smart_mean: float        # paper's SMART mean
    smart_3sigma: float      # paper's 3*sigma (so mean +/- this value)


TABLE1_OPTIMAL: Dict[int, PaperTable2Row] = {
    1: PaperTable2Row(optimal=0.034, smart_mean=0.033, smart_3sigma=1.25e-3),
    2: PaperTable2Row(optimal=0.076, smart_mean=0.073, smart_3sigma=1.35e-3),
    3: PaperTable2Row(optimal=0.035, smart_mean=0.035, smart_3sigma=3.5e-3),
    4: PaperTable2Row(optimal=0.028, smart_mean=0.028, smart_3sigma=4.0e-3),
    5: PaperTable2Row(optimal=0.025, smart_mean=0.025, smart_3sigma=3.5e-3),
    6: PaperTable2Row(optimal=0.031, smart_mean=0.030, smart_3sigma=2.0e-3),
    7: PaperTable2Row(optimal=0.028, smart_mean=0.028, smart_3sigma=5.5e-3),
    8: PaperTable2Row(optimal=0.057, smart_mean=0.057, smart_3sigma=3.5e-3),
    9: PaperTable2Row(optimal=0.020, smart_mean=0.020, smart_3sigma=5.5e-3),
}


def build_params(system_id: int) -> SingleProductParams:
    """Turn a Table 1 row into a :class:`SingleProductParams` instance."""
    sys = TABLE1_SYSTEMS[system_id]
    return SingleProductParams(
        gamma_demand=sys.gamma_demand,
        d=sys.d, lam=sys.lam,
        k=sys.k, mu=sys.mu,
        a=sys.a, b=sys.b,
        r=sys.r, delta=sys.delta,
        S=SHARED_INV["S"], s=SHARED_INV["s"], inv_cap=SHARED_INV["inv_cap"],
        Cd=SHARED_COSTS["Cd"], Cr=SHARED_COSTS["Cr"], Cm=SHARED_COSTS["Cm"],
        prod_count_cap=sys.prod_count_cap,
    )


def list_system_ids() -> List[int]:
    """Return the Table 1 system ids in paper order."""
    return sorted(TABLE1_SYSTEMS)
