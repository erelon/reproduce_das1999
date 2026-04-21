"""Helpers for wrapping a continuous-time decision-epoch env with SMDPfier.

Design
------
``smdpfier.SMDPfier`` was built around the idea that an *Option* is a sequence
of primitive actions, one primitive per tick. Our underlying env is already
event-driven and each ``env.step(a)`` advances the clock from one decision
epoch to the next, with the real sojourn time reported in
``info["sojourn_time"]``. So we use single-action Options (``Option([a], ...)``)
and, when training an SMART-style R-learning agent, pass the real sojourn
from ``info`` to ``agent.learn(...)``, not ``smdpfier``'s integer ``k_exec``.

The options_provider reports which SMDP actions are available in each state,
which lets us use action-masking for e.g. the multi-product problem.
"""
from __future__ import annotations

from typing import Callable, Iterable

from smdpfier import Option, SMDPfier
import gymnasium as gym


def wrap_with_smdpfier(
    env: gym.Env,
    *,
    action_names: dict[int, str] | None = None,
    availability_fn: Callable[[object], Iterable[int]] | None = None,
    max_options: int | None = None,
) -> SMDPfier:
    """Wrap a decision-epoch env with SMDPfier using single-primitive Options.

    Each SMDP action ``a`` in the underlying ``env.action_space`` becomes an
    ``Option`` with ``actions=[a]`` and a stable, human-readable name. When
    ``availability_fn`` is provided, the returned Option catalogue is filtered
    by availability per observation (so SMDPfier's action-mask mechanism
    reflects the true state-dependent SMDP action set).

    Args:
        env: Underlying gymnasium env whose action_space is Discrete.
        action_names: Optional mapping from action-index to label; defaults
            to ``{0: 'a0', 1: 'a1', ...}``.
        availability_fn: Optional ``obs -> iterable[int]``; if supplied, only
            the returned action indices are exposed at a given obs.
        max_options: Maximum number of Options the index interface will
            expose. Defaults to ``env.action_space.n``.

    Returns:
        An ``SMDPfier`` instance ready to use with gym-style step/reset.
    """
    assert isinstance(env.action_space, gym.spaces.Discrete), (
        "wrap_with_smdpfier expects a Discrete action space."
    )
    n_actions = int(env.action_space.n)
    if action_names is None:
        action_names = {a: f"a{a}" for a in range(n_actions)}
    if max_options is None:
        max_options = n_actions

    def _options_provider(obs, info):
        if availability_fn is not None:
            try:
                avail = list(availability_fn(obs))
            except Exception:
                avail = list(range(n_actions))
        else:
            avail = list(range(n_actions))
        return [Option(actions=[a], name=action_names[a]) for a in avail]

    return SMDPfier(
        env,
        options_provider=_options_provider,
        action_interface="index",
        max_options=max_options,
        availability_fn=availability_fn,
    )
