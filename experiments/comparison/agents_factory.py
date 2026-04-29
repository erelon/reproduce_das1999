"""Factory for the three rho-estimator variants under comparison.

The journal paper extends Das et al. 1999 by comparing three average-reward
estimators on the same SMDP environments and identical training protocol:

- ``SMART``: cumulative ratio rho_m = c_m / t_m (Das et al. 1999).
- ``RelaxedSMART``: rho_m = EMA(r) / EMA(tau) (Gosavi 2004).
- ``Harmonic`` / ``WeightedHarmonic``: weighted harmonic mean of per-
  transition rates r/tau (Erel's workshop paper).

This factory enforces *identical parametrisation* across the three: same
``learning_rate``, ``exploration_rate``, ``rho_learning_rate``, ``seed``,
and (when wrapped) the same network architecture. Per HANDOFF.md §7.5 this
is the single most important thing to get right for the comparison to be
defensible.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from SMDP_Agents.agents import (
    SMART,
    RelaxedSMART,
    Harmonic,
    WeightedHarmonic,
    DeepQWrapper,
)


# String tags used throughout the comparison harness.
AGENT_NAMES = ("SMART", "RelaxedSMART", "Harmonic", "WeightedHarmonic")


def get_agent_class(name: str):
    """Return the agent class matching the given tag."""
    table = {
        "SMART": SMART,
        "RelaxedSMART": RelaxedSMART,
        "Harmonic": Harmonic,
        "WeightedHarmonic": WeightedHarmonic,
    }
    if name not in table:
        raise ValueError(f"Unknown agent tag: {name!r}. "
                         f"Available: {list(table)}")
    return table[name]


@dataclass(frozen=True)
class AgentSpec:
    """Identical-protocol parameterisation for the three estimators."""
    name: str
    learning_rate: float = 0.1
    exploration_rate: float = 0.1
    rho_learning_rate: float = 0.1
    with_rho_trick: bool = True


def build_tabular_agent(spec: AgentSpec, *, seed: int,
                        action_space=(0, 1)):
    """Construct a tabular instance of the requested agent class."""
    cls = get_agent_class(spec.name)
    return cls(
        name=f"{spec.name}_seed{seed}",
        action_space=list(action_space),
        learning_rate=spec.learning_rate,
        exploration_rate=spec.exploration_rate,
        rho_learning_rate=spec.rho_learning_rate,
        with_rho_trick=spec.with_rho_trick,
        seed=seed,
    )


def build_deep_agent(spec: AgentSpec, *, seed: int,
                     network_factory: Callable,
                     action_space=(0, 1),
                     input_dim: int = 41,
                     n_actions: int = 2,
                     replay_buffer_size: Optional[int] = 5_000,
                     batch_size: int = 32,
                     target_update_freq: Optional[int] = 500):
    """Construct a DeepQWrapper around the requested agent class."""
    base = build_tabular_agent(spec, seed=seed, action_space=action_space)
    net = network_factory(input_dim=input_dim, n_actions=n_actions)
    return DeepQWrapper(base, net,
                        replay_buffer_size=replay_buffer_size,
                        batch_size=batch_size,
                        target_update_freq=target_update_freq)


def default_specs(rho_learning_rate: float = 0.1) -> tuple:
    """Three specs with identical protocol parameters.

    The default rho_learning_rate (0.1) is the SMDP_Agents default.
    HANDOFF.md §8.4 flags rho_learning_rate as something to confirm with
    Erel's workshop paper; pass a different value here if needed.
    """
    return tuple(
        AgentSpec(name=name, rho_learning_rate=rho_learning_rate)
        for name in AGENT_NAMES
    )
