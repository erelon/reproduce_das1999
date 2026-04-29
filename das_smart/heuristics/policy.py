"""Threshold-policy wrapper for the multi-product env.

Both COR and AR yield a single age threshold ``T``. At any decision epoch
the machine is maintained iff its current age >= T, otherwise the agent
chooses ``continue``.

This module provides :class:`ThresholdPolicy`, a callable that takes a
multi-product observation tuple and returns 0 (continue) or 1 (maintain),
and :func:`evaluate_threshold_policy`, a runner that reports the average
reward rate of executing such a policy on a multi-product env.
"""
from __future__ import annotations

import os
import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable, Sequence



# Index of the "age" entry inside ``MultiProductPMEnv._obs()``: 5 buffers
# come first, then age, then status, then current product.
_AGE_IDX = 5
_STATUS_IDX = 6


@dataclass
class ThresholdPolicy:
    """Maintain when ``age >= T`` and the machine is not currently being
    repaired or maintained (status 2 or 3 in the env)."""
    T: float
    name: str = "ThresholdPolicy"

    def __call__(self, obs: Sequence) -> int:
        age = float(obs[_AGE_IDX])
        status = int(obs[_STATUS_IDX])
        if status in (2, 3):
            return 0
        return 1 if age >= self.T else 0


@dataclass
class PolicyEvalResult:
    avg_reward_rate: float
    sd_reward_rate: float
    total_rewards: list
    total_times: list
    n_failures: list
    n_maintenances: list


def _run_one_seed(params, T, policy_name, seed, horizon):
    """Module-level worker for parallel seed evaluation."""
    from das_smart.envs.multi_product import MultiProductPMEnv
    policy = ThresholdPolicy(T=T, name=policy_name)
    env = MultiProductPMEnv(params=params, horizon=horizon)
    obs, info = env.reset(seed=seed)
    total_r, total_t = 0.0, 0.0
    last_info = info
    while True:
        action = int(policy(obs))
        obs, r, term, trunc, info = env.step(action)
        total_r += float(r)
        total_t += float(info["sojourn_time"])
        last_info = info
        if term or trunc:
            break
    rate = total_r / total_t if total_t > 0 else 0.0
    return {
        "rate": rate,
        "total_r": total_r,
        "total_t": total_t,
        "n_failures": int(last_info.get("n_failures", 0)),
        "n_maintenances": int(last_info.get("n_maintenances", 0)),
        "seed": seed,
    }


def evaluate_threshold_policy(
    env_factory: Callable[[], "object"],
    policy: Callable[[Sequence], int],
    *,
    n_seeds: int = 5,
    horizon: float = 1_000_000.0,
    seed_offset: int = 0,
    params=None,
) -> PolicyEvalResult:
    """Run a callable ``policy(obs) -> {0,1}`` on the multi-product env for
    multiple seeds and report mean and stdev of the avg reward rate.

    If ``params`` is provided (a picklable MultiProductParams), seeds run in
    parallel via ProcessPoolExecutor. Otherwise falls back to sequential."""
    if params is not None and hasattr(policy, 'T'):
        # Parallel path: params is picklable, use module-level worker
        rates, totals_r, totals_t, fails, maints = [], [], [], [], []
        with ProcessPoolExecutor(max_workers=min(n_seeds, os.cpu_count() or 4)) as pool:
            futures = {
                pool.submit(_run_one_seed, params, policy.T, policy.name,
                            seed + seed_offset, horizon): seed
                for seed in range(n_seeds)
            }
            for f in as_completed(futures):
                res = f.result()
                rates.append(res["rate"])
                totals_r.append(res["total_r"])
                totals_t.append(res["total_t"])
                fails.append(res["n_failures"])
                maints.append(res["n_maintenances"])
        sd = statistics.stdev(rates) if len(rates) > 1 else 0.0
        return PolicyEvalResult(
            avg_reward_rate=statistics.mean(rates),
            sd_reward_rate=sd,
            total_rewards=totals_r,
            total_times=totals_t,
            n_failures=fails,
            n_maintenances=maints,
        )

    # Sequential fallback
    rates, totals_r, totals_t, fails, maints = [], [], [], [], []
    for seed in range(n_seeds):
        env = env_factory()
        env.horizon = horizon
        obs, info = env.reset(seed=seed + seed_offset)
        total_r, total_t = 0.0, 0.0
        last_info = info
        while True:
            action = int(policy(obs))
            obs, r, term, trunc, info = env.step(action)
            total_r += float(r)
            total_t += float(info["sojourn_time"])
            last_info = info
            if term or trunc:
                break
        rate = total_r / total_t if total_t > 0 else 0.0
        rates.append(rate)
        totals_r.append(total_r)
        totals_t.append(total_t)
        fails.append(int(last_info.get("n_failures", 0)))
        maints.append(int(last_info.get("n_maintenances", 0)))
    sd = statistics.stdev(rates) if len(rates) > 1 else 0.0
    return PolicyEvalResult(
        avg_reward_rate=statistics.mean(rates),
        sd_reward_rate=sd,
        total_rewards=totals_r,
        total_times=totals_t,
        n_failures=fails,
        n_maintenances=maints,
    )
