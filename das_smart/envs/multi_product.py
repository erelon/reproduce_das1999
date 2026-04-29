"""Continuous-time discrete-event Gymnasium env for the five-product
preventive-maintenance problem of Das, Gosavi, Mahadevan, Marchalleck (1999),
Section 4.2.

Model
-----
A single machine produces five different product types. Each product i has:
- its own Poisson demand process with rate ``gamma_i``,
- its own production-time distribution Gamma(d_i, lam_i),
- its own buffer (S_i, s_i) inventory thresholds, and
- its own per-unit reward r_i (Table 4 of the paper).

System-level (shared across products):
- time-between-failures ~ Gamma(k, mu)  (only ages while producing),
- repair time ~ Gamma(r, delta)  with fixed cost C_r,
- preventive-maintenance time ~ Uniform(a, b)  with cost C_m.

Service / dispatch policy (Section 4.2)
---------------------------------------
The machine produces product i until that buffer reaches S_i. At that point
the agent's *current decision epoch fires*. Otherwise (between epochs) the
service policy chooses what to do:

    "The first option is selected if one or more product buffers are at
    or below their s_i levels. When more than one buffer needs
    replenishment, buffer with the lowest index (i) is given priority.
    The machine vacation ends as soon as any of the buffer levels drop
    to s_i."

That is: when a part of product i is finished and buffer i is at S_i, the
*service policy* decides what to switch to: lowest-index product j with
buffer j ≤ s_j; if none, take a vacation. The agent's only choice at any
decision epoch is between **continue** (let the service policy run) or
**start preventive maintenance**.

Decision epochs (Section 4.2.2)
-------------------------------
"Except for demand arrival, all the remaining event epochs were considered
to be decision epochs." So the agent chooses at:
    - production completion of any part,
    - failure (we lump this with the immediate repair start, see below),
    - repair completion,
    - maintenance completion.

When a failure happens we *don't* prompt the agent — the machine has already
broken and goes straight into repair. The next decision epoch is repair
completion. (This matches the spirit of Section 4.2.2: the agent's choice is
between continuing and maintaining; once the machine has failed, both
options are moot until repair finishes.)

Action set
----------
At every decision epoch the agent chooses:
    0 = continue (run the service policy / dispatch the next part / vacate)
    1 = start preventive maintenance now

Reward
------
Each satisfied demand of product i pays r_i. Repair completion subtracts
C_r. Maintenance completion subtracts C_m. Reward accumulated between two
consecutive decision epochs is what ``step()`` returns; the real
continuous-time sojourn between the two epochs is reported in
``info["sojourn_time"]``.

Observation / state seen by the agent
-------------------------------------
``(b_1, b_2, b_3, b_4, b_5, age, status, current_product)`` where
``status`` ∈ {0=producing, 1=vacation, 2=repair, 3=maintenance} and
``current_product`` ∈ {0, 1, ..., 4} (set up index). ``age`` is a float
(continuous simulation time since last machine renewal — see "renewal"
below).

The thermometer encoding required by the paper's neural net is not applied
here; this env returns a Gym-friendly object dict so a tabular agent or a
network with an explicit encoder can consume it. See
``das_smart.encoding.thermometer`` for the 41-dim encoding.

Renewal semantics
-----------------
The paper is ambiguous about what resets the machine age:
- COR heuristic (§4.2.3) *assumes* repairs do not reset age (minimal repair).
- AR heuristic (§4.2.3) *assumes* both repair and maintenance reset age.
- The simulator's actual behaviour is not explicitly stated.

We follow the AR convention: both **repair** and **preventive maintenance**
reset the age (and resample time-to-failure). This gives the agent a single,
clean "machine_age" feature; the COR comparison is computed analytically and
does not depend on this choice.

(s_i values gap)
----------------
Table 4 lists S_i but not s_i. Since the paper is silent on this, we adopt
``s_i = max(0, S_i - 1)`` by default, mirroring the single-product setting
where ``(S, s) = (3, 2)``. This can be overridden via
``MultiProductParams.s_i``.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces


# ---------------------------------------------------------------------------
# Event-queue helpers
# ---------------------------------------------------------------------------

@dataclass(order=True)
class _Event:
    """An event on the simulation calendar. Ordered by ``time``."""
    time: float
    kind: str = field(compare=False)
    payload: Any = field(default=None, compare=False)


# Event kinds. DEMAND carries the product index in payload.
DEMAND = "demand"
PART_DONE = "part_done"
FAILURE = "failure"
REPAIR_DONE = "repair_done"
MAINT_DONE = "maint_done"


# Machine-status codes (kept in sync with single_product for readability).
M_PRODUCING = 0
M_VACATION = 1
M_REPAIR = 2
M_MAINT = 3


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class MultiProductParams:
    """Parameters of one multi-product problem instance.

    Per-product arrays are length-N where N = number of products (5 in the
    paper). Distributions follow the paper's shape-rate Gamma convention.
    """
    n_products: int = 5
    # Per-product demand rates (Poisson)
    gammas: Sequence[float] = (1/6, 1/9, 1/21, 1/26, 1/30)
    # Per-product production-time Gamma(d_i, lam_i)
    d_i: Sequence[float] = (8, 8, 8, 8, 8)
    lam_i: Sequence[float] = (8/1, 8/2, 8/3, 8/4, 8/5)
    # Per-product buffer thresholds (S_i, s_i). s_i is paper-silent; we
    # default to S_i - 1 (matching the single-product convention).
    S_i: Sequence[int] = (30, 20, 15, 15, 10)
    s_i: Optional[Sequence[int]] = None
    # Per-product unit reward (Table 4)
    rewards: Sequence[float] = (9, 7, 16, 20, 25)
    # Time-to-failure ~ Gamma(k, mu)
    k: float = 6.0
    mu: float = 0.02
    # Repair time ~ Gamma(r, delta)
    r: float = 2.0
    delta: float = 0.04
    # Preventive-maintenance time ~ Uniform(a, b)
    a: float = 10.0
    b: float = 30.0
    # Costs
    Cr: float = 5000.0    # cost per repair (fixed across all 10 systems)
    Cm: float = 500.0     # cost per preventive maintenance (Table 3, system-specific)
    # Discretisation cap for the "machine age" feature exposed to tabular
    # agents. The thermometer encoding caps at ~600 (21 buckets of 30); we
    # use the same default here.
    age_cap: float = 600.0
    # Renewal semantics on repair. AR convention (default True): both repair
    # and maintenance reset age. COR convention (False): only maintenance
    # resets age (minimal repair). Set to False when simulating COR to match
    # that heuristic's assumptions.
    renewal_on_repair: bool = True

    def __post_init__(self):
        n = self.n_products
        for name in ("gammas", "d_i", "lam_i", "S_i", "rewards"):
            v = getattr(self, name)
            if len(v) != n:
                raise ValueError(f"{name} has length {len(v)} but n_products={n}")
        if self.s_i is None:
            self.s_i = tuple(max(0, S - 1) for S in self.S_i)
        elif len(self.s_i) != n:
            raise ValueError(f"s_i has length {len(self.s_i)} but n_products={n}")


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class MultiProductPMEnv(gym.Env):
    """Five-product preventive-maintenance SMDP env.

    One ``step()`` advances from the current decision epoch to the next
    (production / repair / maintenance completion). Demand arrivals are
    processed internally and never returned to the agent. The continuous-
    time sojourn between consecutive decision epochs is reported in
    ``info["sojourn_time"]``.
    """

    metadata = {"render_modes": []}

    def __init__(self, params: Optional[MultiProductParams] = None,
                 horizon: float = 5_000_000.0):
        super().__init__()
        self.p = params if params is not None else MultiProductParams()
        self.horizon = horizon

        n = self.p.n_products
        # Two SMDP actions: 0 = continue, 1 = maintain.
        self.action_space = spaces.Discrete(2)
        # Observation: per-product buffers + age + status + current product.
        # We expose a Dict for clarity; encoders see a tuple via ``_obs``.
        max_S = max(self.p.S_i)
        self.observation_space = spaces.Tuple(
            tuple(spaces.Discrete(S + 1) for S in self.p.S_i)
            + (
                spaces.Box(low=0.0, high=float(self.p.age_cap),
                           shape=(), dtype=np.float32),
                spaces.Discrete(4),     # 4 statuses
                spaces.Discrete(n),     # current product index
            )
        )

        # Internal state, set in reset().
        self._rng: np.random.Generator = np.random.default_rng()
        self._calendar: List[_Event] = []
        self._t: float = 0.0
        self._buffers: List[int] = [0] * n
        self._age: float = 0.0
        self._machine: int = M_VACATION
        self._current_product: int = 0
        self._production_remaining: float = 0.0
        self._failure_remaining: float = 0.0
        # Counters useful for diagnostics / Figure 5 reproduction.
        self._n_failures: int = 0
        self._n_maint: int = 0
        self._t_vacation: float = 0.0
        self._last_status_change: float = 0.0

    # ---------- gymnasium API ----------

    def reset(self, *, seed: Optional[int] = None,
              options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        elif not hasattr(self, "_rng") or self._rng is None:
            self._rng = np.random.default_rng()

        n = self.p.n_products
        self._t = 0.0
        # Start each buffer at its s_i (a sensible neutral starting point —
        # right at the vacation-end threshold).
        self._buffers = [int(self.p.s_i[i]) for i in range(n)]
        self._age = 0.0
        self._n_failures = 0
        self._n_maint = 0
        self._t_vacation = 0.0
        self._last_status_change = 0.0
        self._calendar = []

        # Schedule per-product demands.
        for i in range(n):
            self._schedule_next_demand(i)

        # Decide what to start producing using the service policy. If the
        # service policy says "vacation", we sit until a demand drops a
        # buffer to s_i and triggers a switch.
        self._machine = M_VACATION
        self._current_product = 0
        self._dispatch_service_policy()

        # Advance to the first decision epoch.
        obs, info = self._advance_until_decision_epoch(apply_reward=False)
        # First decision epoch is the system's first PART_DONE / similar.
        return obs, info

    def step(self, action: int):
        assert self.action_space.contains(action), f"invalid action: {action}"
        reward_acc = 0.0
        sojourn_start = self._t

        # Apply the chosen SMDP action.
        if action == 1:
            # Start preventive maintenance.
            t_maint = float(self._rng.uniform(self.p.a, self.p.b))
            self._machine = M_MAINT
            self._n_maint += 1
            self._push(_Event(self._t + t_maint, MAINT_DONE))
            # Drop pending production / failure events; resample on completion.
            self._drop_events({PART_DONE, FAILURE})
            reward_acc -= self.p.Cm
        else:
            # "Continue": fall through to the service policy.
            self._dispatch_service_policy()

        obs, info = self._advance_until_decision_epoch(apply_reward=True,
                                                       reward_acc=reward_acc)
        info["sojourn_time"] = self._t - sojourn_start
        terminated = False
        truncated = self._t >= self.horizon
        return obs, info.pop("_reward"), terminated, truncated, info

    # ---------- core DES loop ----------

    def _advance_until_decision_epoch(self, *, apply_reward: bool,
                                      reward_acc: float = 0.0):
        """Run events until the next decision epoch."""
        while True:
            if not self._calendar:
                break
            ev = heapq.heappop(self._calendar)
            self._t = ev.time
            if self._t >= self.horizon:
                break

            if ev.kind == DEMAND:
                product = int(ev.payload)
                if self._buffers[product] > 0:
                    self._buffers[product] -= 1
                    reward_acc += float(self.p.rewards[product])
                # Vacation ends if any buffer drops to s_i (per service policy).
                if self._machine == M_VACATION and self._any_buffer_below_s():
                    self._dispatch_service_policy()
                # Always re-schedule demand for that product.
                self._schedule_next_demand(product)

            elif ev.kind == PART_DONE:
                # A part of the current product just finished.
                p = self._current_product
                # Tick down failure clock by the time we just produced.
                self._failure_remaining -= self._production_remaining
                if self._failure_remaining < 0:
                    self._failure_remaining = 0.0
                self._age += self._production_remaining
                # Add to inventory (capped at S_i — production stops if full).
                self._buffers[p] = min(self._buffers[p] + 1, int(self.p.S_i[p]))
                # Decision epoch — return to the agent.
                obs = self._obs()
                info = self._info_dict(reward_acc)
                return obs, info

            elif ev.kind == FAILURE:
                # Failure mid-production. Charge the repair cost and start
                # repairing automatically (no agent decision here).
                # Account for the actual time produced before failure.
                self._age += self._failure_remaining
                self._failure_remaining = 0.0
                self._machine = M_REPAIR
                self._n_failures += 1
                reward_acc -= self.p.Cr
                t_repair = self._sample_repair()
                self._push(_Event(self._t + t_repair, REPAIR_DONE))
                self._drop_events({PART_DONE})
                # Repair completion will be the next decision epoch.

            elif ev.kind == REPAIR_DONE:
                # Renewal semantics depend on renewal_on_repair flag.
                # AR convention (default): reset age (full renewal).
                # COR convention: do NOT reset age (minimal repair).
                if self.p.renewal_on_repair:
                    self._age = 0.0
                    self._failure_remaining = self._sample_time_to_failure()
                else:
                    # Minimal repair: machine is "as bad as old". Sample
                    # residual life from the conditional TTF distribution
                    # given the machine's current (unreset) age.
                    self._failure_remaining = self._sample_conditional_ttf(self._age)
                # Decision epoch — return.
                self._machine = M_VACATION  # transient state until agent decides
                obs = self._obs()
                info = self._info_dict(reward_acc)
                return obs, info

            elif ev.kind == MAINT_DONE:
                # Renewal: reset age and resample time-to-failure.
                self._age = 0.0
                self._failure_remaining = self._sample_time_to_failure()
                self._machine = M_VACATION
                obs = self._obs()
                info = self._info_dict(reward_acc)
                return obs, info

            else:
                raise RuntimeError(f"unknown event kind: {ev.kind}")

        # Horizon reached without a new decision epoch.
        obs = self._obs()
        info = self._info_dict(reward_acc, horizon_reached=True)
        return obs, info

    # ---------- service policy / dispatch ----------

    def _any_buffer_below_s(self) -> bool:
        return any(self._buffers[i] <= self.p.s_i[i]
                   for i in range(self.p.n_products))

    def _pick_lowest_index_underfilled(self) -> Optional[int]:
        for i in range(self.p.n_products):
            if self._buffers[i] <= self.p.s_i[i]:
                return i
        return None

    def _dispatch_service_policy(self):
        """Decide what the machine should do next, after a 'continue'-style
        event. Implements the paper's service policy.

        Rule (Section 4.2): "the machine continues to produce a product type
        until the buffer reaches level S_i. At that time, the machine has
        two options, either to begin production of another product type, or
        to take a vacation. The first option is selected if one or more
        product buffers are at or below their s_i levels."
        """
        if self._machine in (M_REPAIR, M_MAINT):
            # The machine is blocked; nothing to dispatch right now.
            return

        cur = self._current_product
        # If the current buffer is not yet at S_cur, keep producing the same.
        if (self._machine == M_PRODUCING and
                self._buffers[cur] < int(self.p.S_i[cur])):
            target = cur
        else:
            # Either we just finished filling the current buffer (b_cur ==
            # S_cur) or we're coming out of vacation/maint/repair. Pick the
            # lowest-index buffer that needs replenishment, else vacation.
            target = self._pick_lowest_index_underfilled()
            if target is None:
                # No buffer needs replenishment → vacation.
                self._machine = M_VACATION
                self._drop_events({PART_DONE, FAILURE})
                return

        self._current_product = target
        self._machine = M_PRODUCING
        # Resample failure_remaining if it's been exhausted.
        if self._failure_remaining <= 0.0:
            if self.p.renewal_on_repair:
                self._failure_remaining = self._sample_time_to_failure()
            else:
                # Minimal repair: sample conditional residual life given age.
                self._failure_remaining = self._sample_conditional_ttf(self._age)
        self._production_remaining = self._sample_production(target)
        self._schedule_production_or_failure()

    # ---------- scheduling helpers ----------

    def _schedule_next_demand(self, product: int):
        gamma = float(self.p.gammas[product])
        if gamma <= 0:
            return
        dt = float(self._rng.exponential(1.0 / gamma))
        self._push(_Event(self._t + dt, DEMAND, payload=product))

    def _schedule_production_or_failure(self):
        if self._machine != M_PRODUCING:
            return
        if self._production_remaining <= self._failure_remaining:
            self._push(_Event(self._t + self._production_remaining, PART_DONE))
        else:
            self._push(_Event(self._t + self._failure_remaining, FAILURE))

    def _drop_events(self, kinds: set):
        self._calendar = [e for e in self._calendar if e.kind not in kinds]
        heapq.heapify(self._calendar)

    def _push(self, ev: _Event):
        heapq.heappush(self._calendar, ev)

    # ---------- distribution samplers ----------

    def _sample_production(self, product: int) -> float:
        d = float(self.p.d_i[product])
        lam = float(self.p.lam_i[product])
        return float(self._rng.gamma(d, 1.0 / lam))

    def _sample_time_to_failure(self) -> float:
        return float(self._rng.gamma(self.p.k, 1.0 / self.p.mu))

    def _sample_conditional_ttf(self, current_age: float) -> float:
        """Sample residual life given the machine has survived to ``current_age``.

        Under minimal repair (COR convention), after a repair at age *a* the
        machine is "as bad as old". The next failure occurs at age *a + Δt*
        where Δt is drawn from the conditional survival distribution:

            P(Δt > x) = (1 − F(a + x)) / (1 − F(a))

        with F the Gamma(k, mu) CDF. We implement this via inverse-CDF:

            Δt = F⁻¹(1 − U · (1 − F(a))) − a,   U ~ Uniform(0,1).
        """
        from scipy import stats
        rv = stats.gamma(a=self.p.k, scale=1.0 / self.p.mu)
        S_a = float(1.0 - rv.cdf(current_age))   # survival at current age
        if S_a <= 1e-15:
            # Machine has essentially used up all its life — next failure
            # is imminent.  Return a tiny positive value.
            return 1e-6
        U = float(self._rng.uniform(0.0, 1.0))
        target_cdf = 1.0 - U * S_a
        target_cdf = min(target_cdf, 1.0 - 1e-15)  # avoid ppf(1.0) = inf
        total_age_at_failure = float(rv.ppf(target_cdf))
        delta = total_age_at_failure - current_age
        return max(delta, 1e-6)

    def _sample_repair(self) -> float:
        return float(self._rng.gamma(self.p.r, 1.0 / self.p.delta))

    # ---------- misc ----------

    def _obs(self) -> Tuple:
        # Tuple: (b1, b2, b3, b4, b5, age, status, current_product)
        age = float(min(self._age, self.p.age_cap))
        return tuple(int(b) for b in self._buffers) + (
            float(age), int(self._machine), int(self._current_product)
        )

    def _info_dict(self, reward_acc: float, horizon_reached: bool = False) -> dict:
        d = {
            "_reward": reward_acc,
            "machine_status": self._machine,
            "machine_age": self._age,
            "current_product": self._current_product,
            "buffers": tuple(self._buffers),
            "sim_time": self._t,
            "n_failures": self._n_failures,
            "n_maintenances": self._n_maint,
        }
        if horizon_reached:
            d["horizon_reached"] = True
        return d
