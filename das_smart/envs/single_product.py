"""Continuous-time discrete-event Gymnasium env for the single-product
preventive-maintenance problem of Das, Gosavi, Mahadevan, Marchalleck (1999).

Model (Section 4.1 of the paper)
--------------------------------
- One machine produces a single product type to satisfy exogenous Poisson demand
  with rate ``gamma``. Demands that arrive with an empty buffer are lost.
- Production time per unit is Gamma(d, lam) (shape, rate).
- Machine uptime between failures is Gamma(k, mu) (shape, rate), accumulated only
  while the machine is actively producing.
- Repair time after a failure is Gamma(r, delta) (shape, rate).
- Preventive maintenance time is Uniform(a, b).
- Inventory policy is (S, s): when inventory reaches S the machine goes on cold
  standby (vacation, no ageing / no failure), resuming when inventory drops to s.

Decision epochs
---------------
Per the paper, the preventive-maintenance decision is made only at the completion
epoch of a part production. At such an epoch the agent chooses:
    action 0 = continue producing
    action 1 = preventively maintain the machine (which resets its age)

If a failure happens while producing, the machine is repaired without an agent
decision. Repair also resets the cumulative production count N (an assumption
consistent with the paper's "If the current inventory is i and the production
count is at least N_i" optimal policy form).

Observation / state for the agent
---------------------------------
The state is the pair (inventory_level, production_count_since_last_renewal),
clipped so the state space is finite for tabular methods. The "renewal" is
either a repair or a preventive maintenance, matching the paper's policy form.

Cost / reward structure
-----------------------
- Cd currency units per satisfied demand (added at every serviced arrival).
- -Cr subtracted at each repair completion.
- -Cm subtracted at each preventive-maintenance completion.
Rewards accumulated between two consecutive decision epochs are returned as the
``reward`` of ``step()``; the real sojourn time between the two epochs is
returned in ``info["sojourn_time"]``.

This env is intended to be wrapped with ``smdpfier.SMDPfier`` (Options of length
one, one Option per SMDP action). See ``das_smart.wrapper`` for the plumbing.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Optional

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


# Event kinds used on the calendar.
DEMAND = "demand"
PART_DONE = "part_done"
FAILURE = "failure"
REPAIR_DONE = "repair_done"
MAINT_DONE = "maint_done"
VAC_END = "vac_end"  # synthetic, signals that inventory dropped to s during vac


# Machine-status codes (for info only; the agent state is (inv, N)).
M_PRODUCING = 0
M_VACATION = 1
M_REPAIR = 2
M_MAINT = 3


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class SingleProductParams:
    """Parameters of one single-product problem instance.

    Distributions follow the paper: shape-rate parametrisation for Gamma,
    i.e. mean = shape / rate, variance = shape / rate**2.
    """
    # Demand (Poisson rate)
    gamma_demand: float = 0.10
    # Production time ~ Gamma(d, lam)
    d: float = 8.0
    lam: float = 0.80
    # Time-to-failure ~ Gamma(k, mu)
    k: float = 8.0
    mu: float = 0.80
    # Preventive-maintenance time ~ Uniform(a, b)
    a: float = 5.0
    b: float = 20.0
    # Repair time ~ Gamma(r, delta)
    r: float = 2.0
    delta: float = 0.01
    # Inventory thresholds
    S: int = 3
    s: int = 2
    # Costs
    Cd: float = 1.0     # revenue per satisfied demand
    Cr: float = 5.0     # cost per repair
    Cm: float = 2.0     # cost per preventive maintenance
    # Caps for the finite-state representation used by tabular agents.
    inv_cap: int = 3
    prod_count_cap: int = 40


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class SingleProductPMEnv(gym.Env):
    """Single-product preventive-maintenance SMDP env.

    One ``step()`` advances the simulation from the current decision epoch to
    the next decision epoch (the next part-production completion), returning
    the real continuous-time sojourn in ``info["sojourn_time"]``.
    """

    metadata = {"render_modes": []}

    def __init__(self, params: Optional[SingleProductParams] = None,
                 horizon: float = 1_000_000.0):
        super().__init__()
        self.p = params if params is not None else SingleProductParams()
        self.horizon = horizon
        # 2 SMDP actions: 0 = continue, 1 = maintain.
        self.action_space = spaces.Discrete(2)
        # Observation: (inventory, production_count) with finite caps.
        self.observation_space = spaces.MultiDiscrete(
            [self.p.inv_cap + 1, self.p.prod_count_cap + 1]
        )
        # Internal state, initialised in reset().
        self._rng: np.random.Generator = np.random.default_rng()
        self._calendar: list[_Event] = []
        self._t: float = 0.0
        self._inv: int = 0
        self._N: int = 0                # production count since last renewal
        self._machine: int = M_VACATION
        self._production_remaining: float = 0.0
        self._failure_remaining: float = 0.0

    # ---------- gymnasium API ----------

    def reset(self, *, seed: Optional[int] = None,
              options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        elif not hasattr(self, "_rng") or self._rng is None:
            self._rng = np.random.default_rng()

        self._t = 0.0
        self._inv = self.p.s          # start at reorder point
        self._N = 0
        self._machine = M_PRODUCING
        self._production_remaining = self._sample_production()
        self._failure_remaining = self._sample_time_to_failure()
        self._calendar = []

        # Seed the calendar.
        self._schedule_next_demand()
        self._schedule_production_or_failure()

        # Advance until the first decision epoch (= first part_done) so that
        # the first observation the agent sees corresponds to a real decision.
        obs, info = self._advance_until_decision_epoch(apply_reward=False)
        return obs, info

    def step(self, action: int):
        """Execute one SMDP action and advance to the next decision epoch."""
        assert self.action_space.contains(action), f"invalid action: {action}"

        reward = 0.0
        sojourn_start = self._t

        # Apply the chosen SMDP action. The current state is "a part just
        # finished", so the book-keeping for that part has already been done
        # in the previous call to ``_advance_until_decision_epoch``.
        if action == 1:
            # Preventively maintain. Schedule completion and block the machine.
            t_maint = float(self._rng.uniform(self.p.a, self.p.b))
            self._machine = M_MAINT
            self._push(_Event(self._t + t_maint, MAINT_DONE))
            # Drop any scheduled production/failure events: they only apply
            # while producing. Sample new ones at the end of maintenance.
            self._drop_events({PART_DONE, FAILURE})
            reward -= self.p.Cm
        else:
            # Continue: if we hit S, take a vacation; else start the next part.
            if self._inv >= self.p.S:
                self._machine = M_VACATION
                self._drop_events({PART_DONE, FAILURE})
                # Vacation ends when inventory drops to s; we treat the arrival
                # of a demand that brings inv to s as the vacation-end trigger.
            else:
                # Keep the existing failure_remaining (machine is not renewed),
                # sample a fresh production time for the next part.
                self._machine = M_PRODUCING
                self._production_remaining = self._sample_production()
                self._schedule_production_or_failure()

        obs, info = self._advance_until_decision_epoch(apply_reward=True,
                                                       reward_acc=reward)
        info["sojourn_time"] = self._t - sojourn_start
        terminated = False
        truncated = self._t >= self.horizon
        return obs, info.pop("_reward"), terminated, truncated, info

    # ---------- core DES loop ----------

    def _advance_until_decision_epoch(self, *, apply_reward: bool,
                                      reward_acc: float = 0.0):
        """Run events until the next part-production completion (= decision
        epoch). Returns (obs, info). ``info['_reward']`` carries the total
        continuous-time reward accumulated during the advance when
        ``apply_reward`` is True.
        """
        while True:
            if not self._calendar:
                # Safety net: should never happen, but avoid infinite loops.
                break
            ev = heapq.heappop(self._calendar)
            self._t = ev.time
            if self._t >= self.horizon:
                # End of simulation horizon; stop advancing.
                break

            if ev.kind == DEMAND:
                if self._inv > 0:
                    self._inv -= 1
                    reward_acc += self.p.Cd
                # Arrival may end a vacation.
                if (self._machine == M_VACATION and
                        self._inv <= self.p.s):
                    # Resume production immediately. Per the paper, during
                    # vacation the machine "does not age or fail", so the
                    # remaining time-to-failure is preserved.
                    self._machine = M_PRODUCING
                    self._production_remaining = self._sample_production()
                    self._schedule_production_or_failure()
                # Always re-schedule demand.
                self._schedule_next_demand()

            elif ev.kind == PART_DONE:
                # A part has just been produced. The machine was producing for
                # _production_remaining time since the previous event; subtract
                # that from the remaining time-to-failure, which carries over.
                self._failure_remaining -= self._production_remaining
                if self._failure_remaining < 0:
                    self._failure_remaining = 0.0
                self._inv = min(self._inv + 1, self.p.S)
                self._N = min(self._N + 1, self.p.prod_count_cap)
                # Decision epoch reached — return to the agent.
                obs = self._obs()
                info = {"_reward": reward_acc,
                        "machine_status": self._machine,
                        "sim_time": self._t,
                        "inventory": self._inv,
                        "production_count": self._N}
                return (obs, info) if apply_reward else (obs, info)

            elif ev.kind == FAILURE:
                # Machine failed. Schedule a repair; reset age on repair.
                self._machine = M_REPAIR
                reward_acc -= self.p.Cr
                t_repair = self._sample_repair()
                self._push(_Event(self._t + t_repair, REPAIR_DONE))
                # Drop any pending production event.
                self._drop_events({PART_DONE})

            elif ev.kind == REPAIR_DONE:
                # Age / production count reset after a repair.
                self._N = 0
                self._failure_remaining = self._sample_time_to_failure()
                if self._inv >= self.p.S:
                    self._machine = M_VACATION
                else:
                    self._machine = M_PRODUCING
                    self._production_remaining = self._sample_production()
                    self._schedule_production_or_failure()

            elif ev.kind == MAINT_DONE:
                # Maintenance complete; reset age.
                self._N = 0
                self._failure_remaining = self._sample_time_to_failure()
                if self._inv >= self.p.S:
                    self._machine = M_VACATION
                else:
                    self._machine = M_PRODUCING
                    self._production_remaining = self._sample_production()
                    self._schedule_production_or_failure()

            else:
                raise RuntimeError(f"unknown event kind: {ev.kind}")

        # Horizon reached without a new decision epoch. Return current obs.
        obs = self._obs()
        info = {"_reward": reward_acc,
                "machine_status": self._machine,
                "sim_time": self._t,
                "inventory": self._inv,
                "production_count": self._N,
                "horizon_reached": True}
        return obs, info

    # ---------- scheduling helpers ----------

    def _schedule_next_demand(self):
        dt = float(self._rng.exponential(1.0 / self.p.gamma_demand))
        self._push(_Event(self._t + dt, DEMAND))

    def _schedule_production_or_failure(self):
        """Pick whichever of (part_done, failure) fires first, schedule only
        that event. When it fires we'll re-schedule the other as needed."""
        if self._machine != M_PRODUCING:
            return
        if self._production_remaining <= self._failure_remaining:
            self._push(_Event(self._t + self._production_remaining, PART_DONE))
        else:
            self._push(_Event(self._t + self._failure_remaining, FAILURE))

    def _drop_events(self, kinds: set[str]):
        self._calendar = [e for e in self._calendar if e.kind not in kinds]
        heapq.heapify(self._calendar)

    def _push(self, ev: _Event):
        heapq.heappush(self._calendar, ev)

    # ---------- distribution samplers ----------

    def _sample_production(self) -> float:
        # Gamma(shape=d, scale=1/lam)
        return float(self._rng.gamma(self.p.d, 1.0 / self.p.lam))

    def _sample_time_to_failure(self) -> float:
        return float(self._rng.gamma(self.p.k, 1.0 / self.p.mu))

    def _sample_repair(self) -> float:
        return float(self._rng.gamma(self.p.r, 1.0 / self.p.delta))

    # ---------- misc ----------

    def _obs(self):
        return (int(min(self._inv, self.p.inv_cap)),
                int(min(self._N, self.p.prod_count_cap)))
