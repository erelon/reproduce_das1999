"""Training loop for SMART / R-learning agents on an SMDPfier-wrapped env.

Key subtlety
------------
``smdpfier`` reports ``info["smdp"]["duration"] == k_exec`` (integer ticks:
number of primitive actions executed). Our underlying env already advances
continuous time per primitive action and returns the real sojourn in
``info["sojourn_time"]``. SMART's update rule requires the **real** sojourn
time, so we pass that value into ``agent.learn(...)``.

We also honour the Darken–Chang–Moody (DCM) search-then-converge decay of the
learning rate and exploration rate described in the paper (Sec. 3.2). The
SMDP_Agents base class does not apply DCM internally, so we mutate the
agent's ``learning_rate`` and ``exploration_rate`` in place per step.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass
class DCMSchedule:
    """Darken–Chang–Moody search-then-converge schedule.

    ``theta_m = theta_0 / (1 + u)`` with ``u = m**2 / (theta_tau + m)``.
    Matches equation shown in Fig. 2 of Das et al. 1999.
    """
    theta_0: float
    theta_tau: float

    def __call__(self, m: int) -> float:
        u = (m * m) / (self.theta_tau + m) if (self.theta_tau + m) > 0 else 0.0
        return self.theta_0 / (1.0 + u)


@dataclass
class TrainResult:
    """Summary of one training run."""
    avg_reward_rate: float
    total_reward: float
    total_time: float
    n_decision_epochs: int
    n_maintenance_actions: int
    rho_trace: list[float] = field(default_factory=list)
    rate_trace: list[float] = field(default_factory=list)  # c_m / t_m over time


def _obs_to_key(obs) -> Any:
    """Convert a Gym observation to a hashable state key for the q_table.

    Falls through to a tuple of ints for tabular envs (single-product); for
    multi-product the agent should be deep and the training loop passes a
    custom encoder via ``encode_state``, in which case this fn isn't called.
    """
    if isinstance(obs, (tuple, list)):
        try:
            return tuple(int(x) for x in obs)
        except (TypeError, ValueError):
            return tuple(obs)
    if isinstance(obs, np.ndarray):
        return tuple(int(x) for x in obs.flatten())
    return obs


def train_smart(
    smdp_env,                                       # SMDPfier-wrapped env
    agent,                                          # instance of SMART (SMDP_Agents)
    *,
    max_decision_epochs: int,
    learning_rate_schedule: DCMSchedule | None = None,
    exploration_rate_schedule: DCMSchedule | None = None,
    log_every: int = 10_000,
    seed: int | None = None,
    action_index_to_label: Callable[[int], int] | None = None,
    encode_state: Callable[[Any], Any] | None = None,
) -> TrainResult:
    """Run one training run and return summary stats.

    ``smdp_env`` must be an SMDPfier-wrapped env whose action space is
    ``Discrete(n)`` representing Option indices. ``agent`` must follow the
    SMDP_Agents interface: ``agent.act(state)`` returns an action from
    ``agent.action_space``, and ``agent.learn(state, action, reward, next_state, time)``.

    The agent's ``action_space`` must be a list of integers matching the
    Option indices (i.e. ``[0, 1, ..., n-1]``).

    ``encode_state`` is an optional callable ``obs -> agent_state``. For the
    multi-product env, set this to e.g. ``thermometer_encode_state`` so the
    agent (typically a :class:`DeepQWrapper`) sees a fixed-length feature
    vector rather than the raw observation tuple.
    """
    def _to_state(obs):
        if encode_state is not None:
            return encode_state(obs)
        return _obs_to_key(obs)

    obs, info = smdp_env.reset(seed=seed)
    state = _to_state(obs)

    total_reward = 0.0
    total_time = 0.0
    n_maint = 0
    rho_trace = []
    rate_trace = []

    for m in range(max_decision_epochs):
        # Apply DCM schedules (acts on the agent in place).
        if learning_rate_schedule is not None:
            agent.learning_rate = learning_rate_schedule(m)
        if exploration_rate_schedule is not None:
            agent.exploration_rate = exploration_rate_schedule(m)

        action = agent.act(state)
        step_out = smdp_env.step(action)
        if len(step_out) == 5:
            next_obs, reward, terminated, truncated, info = step_out
        else:  # gym classic
            next_obs, reward, done, info = step_out
            terminated = done
            truncated = False

        # Real sojourn time (continuous) from our env, not smdpfier's k_exec.
        sojourn = float(info.get("sojourn_time", 1.0))
        next_state = _to_state(next_obs)

        # Track maintenance actions for reporting.
        if action_index_to_label is not None:
            if action_index_to_label(action) == 1:
                n_maint += 1
        elif action == 1:
            n_maint += 1

        agent.learn(state, action, reward, next_state, sojourn)

        total_reward += reward
        total_time += sojourn
        state = next_state

        if (m + 1) % log_every == 0:
            rho_trace.append(float(getattr(agent, "rho", float("nan"))))
            rate_trace.append(total_reward / total_time if total_time > 0 else 0.0)

        if terminated or truncated:
            obs, info = smdp_env.reset()
            state = _to_state(obs)

    return TrainResult(
        avg_reward_rate=(total_reward / total_time) if total_time > 0 else 0.0,
        total_reward=total_reward,
        total_time=total_time,
        n_decision_epochs=max_decision_epochs,
        n_maintenance_actions=n_maint,
        rho_trace=rho_trace,
        rate_trace=rate_trace,
    )


def evaluate_policy(
    smdp_env,
    agent,
    *,
    max_decision_epochs: int,
    seed: int | None = None,
    encode_state: Callable[[Any], Any] | None = None,
) -> TrainResult:
    """Run the greedy (no exploration) policy and report its average reward
    rate. Uses ``agent.eval(state)`` and does not call ``agent.learn(...)``.
    """
    def _to_state(obs):
        if encode_state is not None:
            return encode_state(obs)
        return _obs_to_key(obs)

    obs, info = smdp_env.reset(seed=seed)
    state = _to_state(obs)

    # Snapshot and disable exploration.
    prev_eps = getattr(agent, "exploration_rate", 0.0)
    agent.exploration_rate = 0.0

    total_reward = 0.0
    total_time = 0.0
    n_maint = 0
    try:
        for _ in range(max_decision_epochs):
            # Make sure the state is known to the q-table so ``eval`` works.
            if hasattr(agent, "initialize_table"):
                agent.initialize_table(state)
            action = agent.eval(state)
            step_out = smdp_env.step(action)
            if len(step_out) == 5:
                next_obs, reward, terminated, truncated, info = step_out
            else:
                next_obs, reward, done, info = step_out
                terminated = done
                truncated = False
            sojourn = float(info.get("sojourn_time", 1.0))
            if action == 1:
                n_maint += 1
            total_reward += reward
            total_time += sojourn
            state = _to_state(next_obs)
            if terminated or truncated:
                obs, info = smdp_env.reset()
                state = _to_state(obs)
    finally:
        agent.exploration_rate = prev_eps

    return TrainResult(
        avg_reward_rate=(total_reward / total_time) if total_time > 0 else 0.0,
        total_reward=total_reward,
        total_time=total_time,
        n_decision_epochs=max_decision_epochs,
        n_maintenance_actions=n_maint,
    )
