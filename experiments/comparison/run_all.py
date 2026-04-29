"""Main orchestration script: train every (problem × agent × seed) combo
and dump per-run JSON records.

Per HANDOFF.md §7 this is the central experiment: ``SMART``,
``RelaxedSMART``, and ``Harmonic`` (and optionally ``WeightedHarmonic``)
trained with **identical** protocols across 9 single-product systems and
10 multi-product systems, 40 seeds each in the paper's protocol.

Usage
-----
    # Smoke (~minutes, 3 seeds, 1 system, fast budget)
    python experiments/comparison/run_all.py --smoke

    # All single-product systems with all 4 agents, 5 seeds, ~30 min
    python experiments/comparison/run_all.py --problems single --n-seeds 5 \
        --agents SMART RelaxedSMART Harmonic

    # Full paper protocol (hours)
    python experiments/comparison/run_all.py --paper
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Iterable, List

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_THIS))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(_ROOT))

from das_smart.configs.multi_product_table3 import (
    build_params as build_multi_params,
    list_system_ids as list_multi_ids,
)
from das_smart.configs.single_product_table1 import (
    build_params as build_single_params,
    list_system_ids as list_single_ids,
)
from das_smart.envs.multi_product import MultiProductPMEnv
from das_smart.envs.single_product import SingleProductPMEnv
from das_smart.multi_product_training import (
    _make_encoder,
    build_default_network,
)
from das_smart.train import DCMSchedule, evaluate_policy, train_smart
from das_smart.wrapper import wrap_with_smdpfier

from experiments.comparison import configs as cfg
from experiments.comparison.agents_factory import (
    AGENT_NAMES,
    AgentSpec,
    build_deep_agent,
    build_tabular_agent,
)
from experiments.comparison.save_traces import RunRecord, save_run


# ---------------------------------------------------------------------------
# Single-problem run
# ---------------------------------------------------------------------------

def run_one_single_product(*, system_id: int, agent_name: str, seed: int,
                           n_train_epochs: int, n_eval_epochs: int,
                           horizon: float, theta_tau: float,
                           rho_learning_rate: float) -> RunRecord:
    """Train a tabular agent on a single-product system."""
    spec = AgentSpec(name=agent_name, rho_learning_rate=rho_learning_rate)
    lr_sched = DCMSchedule(theta_0=spec.learning_rate, theta_tau=theta_tau)
    eps_sched = DCMSchedule(theta_0=spec.exploration_rate, theta_tau=theta_tau)

    params = build_single_params(system_id)
    env = SingleProductPMEnv(params=params, horizon=horizon)
    smdp = wrap_with_smdpfier(env)
    agent = build_tabular_agent(spec, seed=seed)

    t0 = time.perf_counter()
    train_res = train_smart(
        smdp, agent,
        max_decision_epochs=n_train_epochs,
        learning_rate_schedule=lr_sched,
        exploration_rate_schedule=eps_sched,
        seed=seed,
        log_every=max(1, n_train_epochs // 50),
    )

    eval_env = SingleProductPMEnv(params=params, horizon=horizon)
    eval_smdp = wrap_with_smdpfier(eval_env)
    eval_res = evaluate_policy(
        eval_smdp, agent,
        max_decision_epochs=n_eval_epochs,
        seed=seed + 10_000,
    )
    elapsed = time.perf_counter() - t0

    return RunRecord(
        problem_kind="single",
        system_id=system_id,
        agent_name=agent_name,
        seed=seed,
        train_rate=train_res.avg_reward_rate,
        eval_rate=eval_res.avg_reward_rate,
        rho_final=(train_res.rho_trace[-1]
                   if train_res.rho_trace else float("nan")),
        n_decision_epochs_train=n_train_epochs,
        n_decision_epochs_eval=n_eval_epochs,
        n_maintenances_train=train_res.n_maintenance_actions,
        n_maintenances_eval=eval_res.n_maintenance_actions,
        wall_seconds=elapsed,
        rho_trace=train_res.rho_trace,
        rate_trace=train_res.rate_trace,
        learning_rate=spec.learning_rate,
        exploration_rate=spec.exploration_rate,
        rho_learning_rate=spec.rho_learning_rate,
        theta_tau_lr=theta_tau,
        theta_tau_eps=theta_tau,
    )


def run_one_multi_product(*, system_id: int, agent_name: str, seed: int,
                          n_train_epochs: int, n_eval_epochs: int,
                          horizon: float, theta_tau: float,
                          rho_learning_rate: float) -> RunRecord:
    """Train a deep agent on a multi-product system."""
    spec = AgentSpec(name=agent_name, rho_learning_rate=rho_learning_rate)
    lr_sched = DCMSchedule(theta_0=spec.learning_rate, theta_tau=theta_tau)
    eps_sched = DCMSchedule(theta_0=spec.exploration_rate, theta_tau=theta_tau)

    params = build_multi_params(system_id)
    encoder = _make_encoder(params)

    env = MultiProductPMEnv(params=params, horizon=horizon)
    smdp = wrap_with_smdpfier(env)
    agent = build_deep_agent(
        spec, seed=seed,
        network_factory=build_default_network,
    )

    t0 = time.perf_counter()
    train_res = train_smart(
        smdp, agent,
        max_decision_epochs=n_train_epochs,
        learning_rate_schedule=lr_sched,
        exploration_rate_schedule=eps_sched,
        seed=seed,
        log_every=max(1, n_train_epochs // 50),
        encode_state=encoder,
    )

    eval_env = MultiProductPMEnv(params=params, horizon=horizon)
    eval_smdp = wrap_with_smdpfier(eval_env)
    eval_res = evaluate_policy(
        eval_smdp, agent,
        max_decision_epochs=n_eval_epochs,
        seed=seed + 10_000,
        encode_state=encoder,
    )
    elapsed = time.perf_counter() - t0

    return RunRecord(
        problem_kind="multi",
        system_id=system_id,
        agent_name=agent_name,
        seed=seed,
        train_rate=train_res.avg_reward_rate,
        eval_rate=eval_res.avg_reward_rate,
        rho_final=(train_res.rho_trace[-1]
                   if train_res.rho_trace else float("nan")),
        n_decision_epochs_train=n_train_epochs,
        n_decision_epochs_eval=n_eval_epochs,
        n_maintenances_train=train_res.n_maintenance_actions,
        n_maintenances_eval=eval_res.n_maintenance_actions,
        wall_seconds=elapsed,
        rho_trace=train_res.rho_trace,
        rate_trace=train_res.rate_trace,
        learning_rate=spec.learning_rate,
        exploration_rate=spec.exploration_rate,
        rho_learning_rate=spec.rho_learning_rate,
        theta_tau_lr=theta_tau,
        theta_tau_eps=theta_tau,
    )


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

def run_sweep(*, problems: Iterable[str],
              agent_names: Iterable[str],
              seeds: Iterable[int],
              n_train_epochs_single: int,
              n_train_epochs_multi: int,
              n_eval_epochs_single: int,
              n_eval_epochs_multi: int,
              horizon_single: float,
              horizon_multi: float,
              theta_tau_single: float,
              theta_tau_multi: float,
              system_ids_single: Iterable[int],
              system_ids_multi: Iterable[int],
              rho_learning_rate: float,
              output_dir: str,
              skip_existing: bool = True) -> List[RunRecord]:
    """Run every combination and persist each as a JSON record."""
    out: List[RunRecord] = []
    problems = list(problems)
    agent_names = list(agent_names)
    seeds = list(seeds)

    if "single" in problems:
        for sid in system_ids_single:
            for an in agent_names:
                with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
                    futures = {
                        pool.submit(run_one_single_product,
                                    system_id=sid, agent_name=an, seed=sd,
                                    n_train_epochs=n_train_epochs_single,
                                    n_eval_epochs=n_eval_epochs_single,
                                    horizon=horizon_single,
                                    theta_tau=theta_tau_single,
                                    rho_learning_rate=rho_learning_rate): sd
                        for sd in seeds
                    }
                    for f in as_completed(futures):
                        rec = f.result()
                        out.append(rec)
                        save_run(rec, output_dir)
                        print(f"[single sys{rec.system_id:>2} {rec.agent_name:<16} seed{rec.seed:>2}] "
                              f"train={rec.train_rate:+.4f} "
                              f"eval={rec.eval_rate:+.4f} "
                              f"rho={rec.rho_final:+.4f} "
                              f"({rec.wall_seconds:.1f}s)")

    if "multi" in problems:
        for sid in system_ids_multi:
            for an in agent_names:
                with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
                    futures = {
                        pool.submit(run_one_multi_product,
                                    system_id=sid, agent_name=an, seed=sd,
                                    n_train_epochs=n_train_epochs_multi,
                                    n_eval_epochs=n_eval_epochs_multi,
                                    horizon=horizon_multi,
                                    theta_tau=theta_tau_multi,
                                    rho_learning_rate=rho_learning_rate): sd
                        for sd in seeds
                    }
                    for f in as_completed(futures):
                        rec = f.result()
                        out.append(rec)
                        save_run(rec, output_dir)
                        print(f"[multi  sys{rec.system_id:>2} {rec.agent_name:<16} seed{rec.seed:>2}] "
                              f"train={rec.train_rate:+.4f} "
                              f"eval={rec.eval_rate:+.4f} "
                              f"rho={rec.rho_final:+.4f} "
                              f"({rec.wall_seconds:.1f}s)")

    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Compare SMART / Relaxed SMART / Harmonic on the Das 1999 envs.",
    )
    ap.add_argument("--problems", nargs="+",
                    choices=["single", "multi"],
                    default=["single"])
    ap.add_argument("--agents", nargs="+",
                    choices=list(AGENT_NAMES),
                    default=["SMART", "RelaxedSMART", "Harmonic"])
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--single-systems", type=int, nargs="+",
                    default=cfg.SINGLE_PRODUCT_SYSTEM_IDS)
    ap.add_argument("--multi-systems", type=int, nargs="+",
                    default=cfg.MULTI_PRODUCT_SYSTEM_IDS)
    ap.add_argument("--single-train-epochs", type=int,
                    default=cfg.SINGLE_PRODUCT_N_TRAIN_EPOCHS)
    ap.add_argument("--multi-train-epochs", type=int,
                    default=cfg.MULTI_PRODUCT_N_TRAIN_EPOCHS)
    ap.add_argument("--single-eval-epochs", type=int,
                    default=cfg.SINGLE_PRODUCT_N_EVAL_EPOCHS)
    ap.add_argument("--multi-eval-epochs", type=int,
                    default=cfg.MULTI_PRODUCT_N_EVAL_EPOCHS)
    ap.add_argument("--theta-tau-single", type=float,
                    default=cfg.SINGLE_PRODUCT_DCM_THETA_TAU)
    ap.add_argument("--theta-tau-multi", type=float,
                    default=cfg.MULTI_PRODUCT_DCM_THETA_TAU)
    ap.add_argument("--rho-learning-rate", type=float, default=0.1)
    ap.add_argument("--output-dir",
                    default="results/comparison")
    ap.add_argument("--smoke", action="store_true",
                    help="Use a tiny budget for end-to-end testing.")
    ap.add_argument("--paper", action="store_true",
                    help="Match the paper's full protocol (40 seeds, 1M/5M epochs).")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.smoke:
        args.n_seeds = 2
        args.single_train_epochs = 20_000
        args.multi_train_epochs = 5_000
        args.single_eval_epochs = 10_000
        args.multi_eval_epochs = 2_000
        args.single_systems = (1,)
        args.multi_systems = (1,)
    if args.paper:
        args.n_seeds = 40
        args.single_train_epochs = cfg.SINGLE_PRODUCT_N_TRAIN_EPOCHS
        args.multi_train_epochs = cfg.MULTI_PRODUCT_N_TRAIN_EPOCHS

    print("Comparison run config:")
    print(f"  problems={args.problems}  agents={args.agents}  seeds={args.n_seeds}")
    print(f"  single: {args.single_train_epochs:,} train epochs, "
          f"systems={list(args.single_systems)}")
    print(f"  multi:  {args.multi_train_epochs:,} train epochs, "
          f"systems={list(args.multi_systems)}")
    print(f"  output: {args.output_dir}")
    print()

    seeds = tuple(range(args.n_seeds))
    run_sweep(
        problems=args.problems,
        agent_names=args.agents,
        seeds=seeds,
        n_train_epochs_single=args.single_train_epochs,
        n_train_epochs_multi=args.multi_train_epochs,
        n_eval_epochs_single=args.single_eval_epochs,
        n_eval_epochs_multi=args.multi_eval_epochs,
        horizon_single=cfg.SINGLE_PRODUCT_HORIZON,
        horizon_multi=cfg.MULTI_PRODUCT_HORIZON,
        theta_tau_single=args.theta_tau_single,
        theta_tau_multi=args.theta_tau_multi,
        system_ids_single=args.single_systems,
        system_ids_multi=args.multi_systems,
        rho_learning_rate=args.rho_learning_rate,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
