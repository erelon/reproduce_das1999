"""Helpers for training and evaluating SMART-style agents on the
multi-product preventive-maintenance env (Section 4.2 of Das et al. 1999).

Glues together:
- ``MultiProductPMEnv`` (continuous-time DES),
- ``smdpfier`` (single-primitive Options for the action interface),
- ``thermometer_encode_state`` (the paper's 41-dim "thermometer" encoding),
- ``DeepQWrapper`` (turns any ``ContinuousQLearning``-derived agent into a
  Deep-Q network),
- ``train_smart`` / ``evaluate_policy`` (the search-then-converge training
  loop and greedy evaluator from ``das_smart.train``).

The user picks the ``rho`` estimator by passing the **agent class**
(``SMART``, ``RelaxedSMART``, ``Harmonic``, ...). Everything else is held
fixed so the resulting comparison is defensible (per HANDOFF.md §7.2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Type

import numpy as np

from das_smart.encoding import (
    AGE_BUCKET_SIZE,
    AGE_N_BUCKETS,
    encoded_state_dim,
    thermometer_encode_state,
)
from das_smart.envs.multi_product import MultiProductPMEnv, MultiProductParams
from das_smart.train import DCMSchedule, evaluate_policy, train_smart
from das_smart.wrapper import wrap_with_smdpfier


def _make_encoder(params: MultiProductParams) -> Callable[[Any], np.ndarray]:
    """Return a thermometer encoder tailored to ``params``' buffer sizes."""
    S_i = tuple(int(s) for s in params.S_i)

    def encode(obs):
        return thermometer_encode_state(obs, S_i=S_i,
                                        bucket_size=AGE_BUCKET_SIZE,
                                        n_age_buckets=AGE_N_BUCKETS)
    return encode


def build_default_network(input_dim: int = 41,
                          hidden: int = 32,
                          n_actions: int = 2):
    """Default feed-forward net for the multi-product problem.

    The paper used a feed-forward net per action with the thermometer
    encoding; we just use a single-network multi-output head, which is
    equivalent at this scale and what the SMDP_Agents ``DeepQWrapper``
    expects.
    """
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(input_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, n_actions),
    )


@dataclass
class MultiProductRunResult:
    train_rate: float
    eval_rate: float
    rho_final: float
    n_maint_train: int
    n_maint_eval: int
    rho_trace: list = field(default_factory=list)
    rate_trace: list = field(default_factory=list)


def train_multi_product(
    *,
    params: MultiProductParams,
    agent_cls: Type,
    n_train_epochs: int,
    n_eval_epochs: int,
    seed: int,
    horizon: float = 5_000_000.0,
    lr_sched: Optional[DCMSchedule] = None,
    eps_sched: Optional[DCMSchedule] = None,
    rho_learning_rate: float = 0.1,
    network_factory: Optional[Callable] = None,
    target_update_freq: Optional[int] = 500,
    replay_buffer_size: Optional[int] = 5_000,
    batch_size: int = 32,
    log_every: Optional[int] = None,
) -> MultiProductRunResult:
    """Train ``agent_cls`` (``SMART`` / ``RelaxedSMART`` / ``Harmonic`` ...)
    on a single multi-product system and return train+eval stats.
    """
    from SMDP_Agents.agents import DeepQWrapper

    if lr_sched is None:
        lr_sched = DCMSchedule(theta_0=0.1, theta_tau=10**11)
    if eps_sched is None:
        eps_sched = DCMSchedule(theta_0=0.1, theta_tau=10**11)
    if network_factory is None:
        network_factory = build_default_network
    if log_every is None:
        log_every = max(1, n_train_epochs // 20)

    encoder = _make_encoder(params)

    # ---- Train ----
    env = MultiProductPMEnv(params=params, horizon=horizon)
    smdp = wrap_with_smdpfier(env)

    base = agent_cls(
        name=f"{agent_cls.__name__}_seed{seed}",
        action_space=[0, 1],
        learning_rate=lr_sched.theta_0,
        exploration_rate=eps_sched.theta_0,
        rho_learning_rate=rho_learning_rate,
        seed=seed,
    )
    net = network_factory(input_dim=encoded_state_dim(),
                          n_actions=2)
    agent = DeepQWrapper(base, net,
                         replay_buffer_size=replay_buffer_size,
                         batch_size=batch_size,
                         target_update_freq=target_update_freq)

    train_result = train_smart(
        smdp, agent,
        max_decision_epochs=n_train_epochs,
        learning_rate_schedule=lr_sched,
        exploration_rate_schedule=eps_sched,
        seed=seed,
        log_every=log_every,
        encode_state=encoder,
    )

    # ---- Eval ----
    eval_env = MultiProductPMEnv(params=params, horizon=horizon)
    eval_smdp = wrap_with_smdpfier(eval_env)
    eval_result = evaluate_policy(
        eval_smdp, agent,
        max_decision_epochs=n_eval_epochs,
        seed=seed + 10_000,
        encode_state=encoder,
    )

    return MultiProductRunResult(
        train_rate=train_result.avg_reward_rate,
        eval_rate=eval_result.avg_reward_rate,
        rho_final=(train_result.rho_trace[-1]
                   if train_result.rho_trace else float("nan")),
        n_maint_train=train_result.n_maintenance_actions,
        n_maint_eval=eval_result.n_maintenance_actions,
        rho_trace=train_result.rho_trace,
        rate_trace=train_result.rate_trace,
    )
