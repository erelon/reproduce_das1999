"""Reproduce Table 2 of Das et al. 1999: SMART on all 9 single-product systems.

Runs, per system, ``n_seeds`` independent training runs of SMART for
``n_epochs`` decision epochs on that system's parameters (Table 1),
evaluates the greedy policy, and emits two artifacts:

    results/table2_<timestamp>.csv  — one row per (system, seed)
    results/table2_<timestamp>.md   — summary table, one row per system,
                                      next to the paper's Table 2 values

HANDOFF.md section 6 P0 acceptance: "a script experiments/reproduce_table2.py
that runs all 9 systems and emits a markdown or CSV table comparable to
the paper's Table 2."

The paper used 40 seeds x 1M time units per system. That's ~hours of CPU
for all 9. Default here is a cheaper configuration (5 seeds, 200k
decision epochs) intended as a smoke test; pass ``--paper`` to run the
full 40x1M protocol.

Usage
-----
    # Smoke: 5 seeds, 200k epochs, all 9 systems (~few minutes)
    python experiments/reproduce_table2.py

    # Match the paper: 40 seeds, 1M time-unit horizon (hours)
    python experiments/reproduce_table2.py --paper

    # Just systems 1 and 8, 3 seeds, smaller training budget
    python experiments/reproduce_table2.py --systems 1 8 --n-seeds 3 --n-epochs 50000

    # Tune the DCM schedule (HANDOFF.md section 4 suggests smaller
    # theta_tau to close the System 1 gap):
    python experiments/reproduce_table2.py --theta-tau-lr 50000 --theta-tau-eps 50000
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import List

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS)
sys.path.insert(0, _ROOT)
# SMDP_Agents is a sibling directory; putting its parent (not itself) on
# sys.path lets us import it as a namespace package per PEP 420.
sys.path.insert(0, os.path.dirname(_ROOT))

from das_smart import (
    SingleProductPMEnv,
    wrap_with_smdpfier,
    DCMSchedule,
    train_smart,
    evaluate_policy,
)
from das_smart.configs import (
    TABLE1_SYSTEMS,
    TABLE1_OPTIMAL,
    build_params,
    list_system_ids,
)


@dataclass
class RunRecord:
    """Result of one (system, seed) training run and its greedy eval."""
    system_id: int
    seed: int
    train_rate: float
    eval_rate: float
    rho_final: float
    n_maint_eval: int
    wall_seconds: float


def run_one(system_id: int, seed: int, *, n_epochs: int, eval_epochs: int,
            horizon: float, lr_sched: DCMSchedule,
            eps_sched: DCMSchedule) -> RunRecord:
    """Train SMART on one system with one seed, evaluate greedy, return record."""
    from SMDP_Agents.agents import SMART  # imported lazily so --help works without it

    t_start = time.perf_counter()

    params = build_params(system_id)
    env = SingleProductPMEnv(params=params, horizon=horizon)
    smdp = wrap_with_smdpfier(env)

    agent = SMART(
        name=f"SMART_sys{system_id}_seed{seed}",
        action_space=[0, 1],
        learning_rate=lr_sched.theta_0,
        exploration_rate=eps_sched.theta_0,
        rho_learning_rate=0.1,
        seed=seed,
    )

    train_result = train_smart(
        smdp, agent,
        max_decision_epochs=n_epochs,
        learning_rate_schedule=lr_sched,
        exploration_rate_schedule=eps_sched,
        seed=seed,
        log_every=max(1, n_epochs // 20),
    )

    # Fresh env for eval on a disjoint seed, per paper protocol.
    eval_env = SingleProductPMEnv(params=params, horizon=horizon)
    eval_smdp = wrap_with_smdpfier(eval_env)
    eval_result = evaluate_policy(
        eval_smdp, agent,
        max_decision_epochs=eval_epochs,
        seed=seed + 10_000,
    )

    return RunRecord(
        system_id=system_id,
        seed=seed,
        train_rate=train_result.avg_reward_rate,
        eval_rate=eval_result.avg_reward_rate,
        rho_final=(train_result.rho_trace[-1]
                   if train_result.rho_trace else float("nan")),
        n_maint_eval=eval_result.n_maintenance_actions,
        wall_seconds=time.perf_counter() - t_start,
    )


def summarise(records: List[RunRecord]) -> dict:
    """Group records by system_id and compute mean/std of the eval rate."""
    by_sys: dict = {}
    for rec in records:
        by_sys.setdefault(rec.system_id, []).append(rec)
    summary = {}
    for sid, recs in by_sys.items():
        eval_rates = [r.eval_rate for r in recs]
        mean = statistics.mean(eval_rates)
        sd = statistics.stdev(eval_rates) if len(eval_rates) > 1 else 0.0
        summary[sid] = {
            "n_seeds": len(recs),
            "eval_rate_mean": mean,
            "eval_rate_sd": sd,
            "eval_rate_3sd": 3 * sd,
            "paper_optimum": TABLE1_OPTIMAL[sid].optimal,
            "paper_smart_mean": TABLE1_OPTIMAL[sid].smart_mean,
            "paper_smart_3sd": TABLE1_OPTIMAL[sid].smart_3sigma,
            "total_wall_seconds": sum(r.wall_seconds for r in recs),
        }
    return summary


def write_csv(records: List[RunRecord], path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system_id", "seed", "train_rate", "eval_rate",
                    "rho_final", "n_maint_eval", "wall_seconds"])
        for r in records:
            w.writerow([r.system_id, r.seed, f"{r.train_rate:.6f}",
                        f"{r.eval_rate:.6f}", f"{r.rho_final:.6f}",
                        r.n_maint_eval, f"{r.wall_seconds:.2f}"])


def write_markdown(summary: dict, path: str, *, n_epochs: int,
                   eval_epochs: int) -> None:
    lines = [
        "# Reproduction of Das et al. 1999, Table 2",
        "",
        f"Training: {n_epochs:,} decision epochs per seed.",
        f"Evaluation: {eval_epochs:,} greedy decision epochs on a fresh seed.",
        "",
        "| System | Our mean | Our 3·sd | Paper optimum | Paper SMART mean | Paper SMART 3·sd | Within paper band? |",
        "|-------:|---------:|---------:|--------------:|-----------------:|-----------------:|:-------------------|",
    ]
    for sid in sorted(summary):
        s = summary[sid]
        ours = s["eval_rate_mean"]
        paper_lo = s["paper_smart_mean"] - s["paper_smart_3sd"]
        paper_hi = s["paper_smart_mean"] + s["paper_smart_3sd"]
        within = paper_lo <= ours <= paper_hi
        lines.append(
            f"| {sid} | {ours:+.4f} | {s['eval_rate_3sd']:.4f} | "
            f"{s['paper_optimum']:.3f} | {s['paper_smart_mean']:.3f} | "
            f"{s['paper_smart_3sd']:.2e} | {'yes' if within else 'NO'} |"
        )
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Reproduce Table 2 of Das et al. 1999 (SMART on 9 single-product systems).",
    )
    ap.add_argument("--systems", type=int, nargs="+",
                    default=list_system_ids(),
                    help="Which system ids to run (default: all 9).")
    ap.add_argument("--n-seeds", type=int, default=5,
                    help="Independent training seeds per system (default: 5).")
    ap.add_argument("--n-epochs", type=int, default=200_000,
                    help="Training decision epochs per seed (default: 200k).")
    ap.add_argument("--eval-epochs", type=int, default=50_000,
                    help="Greedy-eval decision epochs per seed (default: 50k).")
    ap.add_argument("--horizon", type=float, default=1e9,
                    help="Env sim-time horizon (default: effectively unbounded).")
    ap.add_argument("--theta-0-lr", type=float, default=0.1,
                    help="DCM theta_0 for the learning-rate schedule.")
    ap.add_argument("--theta-tau-lr", type=float, default=10_000.0,
                    help="DCM theta_tau for the learning-rate schedule. "
                         "HANDOFF suggests 50k as a diagnostic to close "
                         "the System 1 gap.")
    ap.add_argument("--theta-0-eps", type=float, default=0.1,
                    help="DCM theta_0 for the exploration-rate schedule.")
    ap.add_argument("--theta-tau-eps", type=float, default=10_000.0,
                    help="DCM theta_tau for the exploration-rate schedule.")
    ap.add_argument("--output-dir", default="results",
                    help="Directory to write CSV and markdown into.")
    ap.add_argument("--paper", action="store_true",
                    help="Override protocol to match paper: 40 seeds and "
                         "1M-time-unit horizon (hours of CPU).")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.paper:
        args.n_seeds = 40
        args.horizon = 1e6
        # Paper does not specify n_epochs for single product, so we just
        # let the env horizon be the stopping condition in practice
        # (a big n_epochs that will hit horizon first).
        args.n_epochs = max(args.n_epochs, 1_000_000)

    os.makedirs(args.output_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(args.output_dir, f"table2_{stamp}.csv")
    md_path = os.path.join(args.output_dir, f"table2_{stamp}.md")

    lr_sched = DCMSchedule(theta_0=args.theta_0_lr, theta_tau=args.theta_tau_lr)
    eps_sched = DCMSchedule(theta_0=args.theta_0_eps, theta_tau=args.theta_tau_eps)

    systems = [s for s in args.systems if s in TABLE1_SYSTEMS]
    missing = set(args.systems) - set(systems)
    if missing:
        print(f"[warn] unknown system ids skipped: {sorted(missing)}")

    print(f"Reproducing Table 2 rows for systems {systems}")
    print(f"  {args.n_seeds} seeds x {args.n_epochs:,} epochs per system, "
          f"eval {args.eval_epochs:,} epochs")
    print(f"  lr schedule: theta_0={args.theta_0_lr}, theta_tau={args.theta_tau_lr}")
    print(f"  eps schedule: theta_0={args.theta_0_eps}, theta_tau={args.theta_tau_eps}")
    print()

    from concurrent.futures import ProcessPoolExecutor, as_completed

    records: List[RunRecord] = []
    for sid in systems:
        opt = TABLE1_OPTIMAL[sid].optimal
        print(f"System {sid} (paper optimum = {opt:.3f}):")
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            futures = {
                pool.submit(run_one, sid, seed,
                            n_epochs=args.n_epochs,
                            eval_epochs=args.eval_epochs,
                            horizon=args.horizon,
                            lr_sched=lr_sched,
                            eps_sched=eps_sched): seed
                for seed in range(args.n_seeds)
            }
            for f in as_completed(futures):
                rec = f.result()
                records.append(rec)
                print(f"  seed={rec.seed:>2}  train={rec.train_rate:+.4f}  "
                      f"eval={rec.eval_rate:+.4f}  rho={rec.rho_final:+.4f}  "
                      f"n_maint={rec.n_maint_eval:<4}  "
                      f"({rec.wall_seconds:.1f}s)")
        # Per-system running summary for impatient operators.
        rates = [r.eval_rate for r in records if r.system_id == sid]
        if len(rates) > 1:
            print(f"  ---> sys {sid}: eval mean = {statistics.mean(rates):+.4f}, "
                  f"3*sd = {3*statistics.stdev(rates):.4f} "
                  f"(paper: {TABLE1_OPTIMAL[sid].smart_mean:+.3f} +/- "
                  f"{TABLE1_OPTIMAL[sid].smart_3sigma:.2e})")
        print()

    write_csv(records, csv_path)
    summary = summarise(records)
    write_markdown(summary, md_path, n_epochs=args.n_epochs,
                   eval_epochs=args.eval_epochs)

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print()
    # Repeat the summary to stdout for convenience.
    with open(md_path) as f:
        print(f.read())
    return 0


if __name__ == "__main__":
    sys.exit(main())
