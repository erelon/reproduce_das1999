"""Reproduce Table 5 of Das et al. 1999.

Each of the 10 multi-product systems (Table 3) is evaluated three ways:

1. **COR heuristic**: maintain when machine age >= T_COR, where T_COR
   maximises operational availability under minimal-repair (Gertsbakh 1976).
2. **AR heuristic**: maintain when age >= T_AR, where T_AR minimises the
   renewal-reward expected-cost rate.
3. **SMART agent**: a deep Q-learning variant trained on the env with the
   thermometer state encoding.

Outputs:
- ``results/table5_<timestamp>.csv``  one row per (system, method, seed)
- ``results/table5_<timestamp>.md``   summary table per system

Defaults match a fast smoke test (3 seeds, short horizon). Pass ``--paper``
for the paper's protocol (5M training epochs and 30 eval seeds × 2.5M time
units). The smoke config completes in a few minutes; ``--paper`` is hours
of GPU.

Usage
-----
    python experiments/reproduce_table5.py
    python experiments/reproduce_table5.py --systems 1 2 --n-train-epochs 200000
    python experiments/reproduce_table5.py --paper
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
sys.path.insert(0, os.path.dirname(_ROOT))

from das_smart.configs.multi_product_table3 import (
    TABLE3_SYSTEMS,
    TABLE5_PAPER,
    build_params,
    list_system_ids,
)
from das_smart.envs.multi_product import MultiProductPMEnv
from das_smart.heuristics import (
    ThresholdPolicy,
    ar_threshold,
    cor_threshold,
    evaluate_threshold_policy,
)


@dataclass
class RunRecord:
    system_id: int
    method: str           # "COR", "AR", "SMART"
    seed: int
    rate: float
    n_failures: int
    n_maintenances: int
    wall_seconds: float


def eval_heuristic(system_id: int, name: str, T: float, *,
                   n_seeds: int, horizon: float) -> List[RunRecord]:
    """Evaluate a fixed-threshold policy over ``n_seeds``.

    COR uses minimal-repair convention (renewal_on_repair=False);
    AR uses full renewal (renewal_on_repair=True)."""
    policy = ThresholdPolicy(T=T, name=name)
    # Match the heuristic's renewal assumption in the simulator.
    renewal = (name != "COR")
    params = build_params(system_id, renewal_on_repair=renewal)

    def _factory():
        return MultiProductPMEnv(params=params, horizon=horizon)

    t_start = time.perf_counter()
    res = evaluate_threshold_policy(_factory, policy,
                                    n_seeds=n_seeds, horizon=horizon,
                                    params=params)
    elapsed = time.perf_counter() - t_start
    records = []
    per_seed = elapsed / max(n_seeds, 1)
    for i, rate in enumerate(zip(res.total_rewards, res.total_times,
                                  res.n_failures, res.n_maintenances)):
        tr, tt, nf, nm = rate
        records.append(RunRecord(
            system_id=system_id, method=name, seed=i,
            rate=tr / tt if tt > 0 else 0.0,
            n_failures=nf, n_maintenances=nm,
            wall_seconds=per_seed,
        ))
    return records


def _train_one_seed(system_id, seed, n_train_epochs, n_eval_epochs,
                    horizon, theta_tau_lr, theta_tau_eps):
    from SMDP_Agents.agents import SMART
    from das_smart.multi_product_training import train_multi_product
    from das_smart.train import DCMSchedule

    params = build_params(system_id)
    lr_sched = DCMSchedule(theta_0=0.1, theta_tau=theta_tau_lr)
    eps_sched = DCMSchedule(theta_0=0.1, theta_tau=theta_tau_eps)

    t_start = time.perf_counter()
    res = train_multi_product(
        params=params,
        agent_cls=SMART,
        n_train_epochs=n_train_epochs,
        n_eval_epochs=n_eval_epochs,
        seed=seed,
        horizon=horizon,
        lr_sched=lr_sched,
        eps_sched=eps_sched,
    )
    elapsed = time.perf_counter() - t_start
    return RunRecord(
        system_id=system_id, method="SMART", seed=seed,
        rate=res.eval_rate, n_failures=-1,
        n_maintenances=res.n_maint_eval,
        wall_seconds=elapsed,
    ), res.rho_final, elapsed


def train_smart(system_id: int, *,
                n_train_epochs: int, n_eval_epochs: int,
                horizon: float, n_seeds: int,
                theta_tau_lr: float, theta_tau_eps: float) -> List[RunRecord]:
    """Train SMART on one system and return per-seed greedy-eval rates."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    records: List[RunRecord] = []
    with ProcessPoolExecutor(max_workers=os.cpu_count() -4) as pool:
        futures = {
            pool.submit(_train_one_seed, system_id, seed,
                        n_train_epochs, n_eval_epochs, horizon,
                        theta_tau_lr, theta_tau_eps): seed
            for seed in range(n_seeds)
        }
        for f in as_completed(futures):
            rec, rho_final, elapsed = f.result()
            records.append(rec)
            print(f"  SMART seed={rec.seed:>2}  eval={rec.rate:+.3f}  "
                  f"rho={rho_final:+.3f}  ({elapsed:.1f}s)")
    return records


def summarise(records: List[RunRecord]) -> dict:
    by = {}
    for r in records:
        by.setdefault((r.system_id, r.method), []).append(r.rate)
    summary = {}
    for (sid, method), rates in by.items():
        summary[(sid, method)] = {
            "n": len(rates),
            "mean": statistics.mean(rates),
            "sd": statistics.stdev(rates) if len(rates) > 1 else 0.0,
        }
    return summary


def write_csv(records: List[RunRecord], path: str):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system_id", "method", "seed", "rate",
                    "n_failures", "n_maintenances", "wall_seconds"])
        for r in records:
            w.writerow([r.system_id, r.method, r.seed,
                        f"{r.rate:.4f}", r.n_failures,
                        r.n_maintenances, f"{r.wall_seconds:.2f}"])


def write_markdown(summary: dict, path: str, *,
                   n_train_epochs: int, eval_horizon: float):
    lines = [
        "# Reproduction of Das et al. 1999, Table 5",
        "",
        f"COR/AR: closed-form thresholds, evaluated on horizon {eval_horizon:.0e} time units.",
        f"SMART:  trained for {n_train_epochs:,} decision epochs per seed.",
        "",
        ("| System | Our COR | Our AR | Our SMART | "
         "Paper COR | Paper AR | Paper SMART |"),
        ("|-------:|--------:|-------:|----------:|"
         "----------:|---------:|------------:|"),
    ]
    sids = sorted({sid for (sid, _) in summary})
    for sid in sids:
        cor = summary.get((sid, "COR"), {})
        ar = summary.get((sid, "AR"), {})
        sm = summary.get((sid, "SMART"), {})
        paper = TABLE5_PAPER.get(sid)
        lines.append(
            f"| {sid} "
            f"| {cor.get('mean', float('nan')):+.3f} "
            f"| {ar.get('mean', float('nan')):+.3f} "
            f"| {sm.get('mean', float('nan')):+.3f} "
            f"| {paper.cor:+.3f} "
            f"| {paper.ar:+.3f} "
            f"| {paper.smart:+.3f} |"
        )
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Reproduce Table 5 (multi-product) of Das et al. 1999.",
    )
    ap.add_argument("--systems", type=int, nargs="+",
                    default=list_system_ids())
    ap.add_argument("--n-seeds", type=int, default=3,
                    help="Seeds per (system, method).")
    ap.add_argument("--n-train-epochs", type=int, default=200_000,
                    help="SMART training decision epochs per seed.")
    ap.add_argument("--n-eval-epochs", type=int, default=50_000,
                    help="Greedy-eval decision epochs per seed.")
    ap.add_argument("--horizon", type=float, default=5_000_000.0,
                    help="Env sim-time horizon (default 5e6 ≈ paper's 2.5e6 × 2).")
    ap.add_argument("--theta-tau-lr", type=float, default=1e11,
                    help="DCM theta_tau for the learning-rate schedule "
                         "(paper uses 10^11 for multi-product).")
    ap.add_argument("--theta-tau-eps", type=float, default=1e11)
    ap.add_argument("--output-dir", default="results")
    ap.add_argument("--skip-smart", action="store_true",
                    help="Run only COR/AR (much faster).")
    ap.add_argument("--paper", action="store_true",
                    help="Override to paper's protocol: 30 seeds, 5M train epochs.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.paper:
        args.n_seeds = 30
        args.n_train_epochs = 5_000_000
        args.n_eval_epochs = 1_000_000  # ~ 2.5M time units

    os.makedirs(args.output_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(args.output_dir, f"table5_{stamp}.csv")
    md_path = os.path.join(args.output_dir, f"table5_{stamp}.md")

    systems = [s for s in args.systems if s in TABLE3_SYSTEMS]

    print(f"Reproducing Table 5 for systems {systems}")
    print(f"  COR/AR seeds: {args.n_seeds}  horizon: {args.horizon:.0e}")
    if not args.skip_smart:
        print(f"  SMART seeds: {args.n_seeds}  train: {args.n_train_epochs:,} epochs")
    print()

    records: List[RunRecord] = []
    for sid in systems:
        s = TABLE3_SYSTEMS[sid]
        Tcor = cor_threshold(s.k, s.mu, s.mean_repair_time, s.mean_maintenance_time)
        Tar = ar_threshold(s.k, s.mu, s.mean_repair_time, s.mean_maintenance_time,
                            s.Cr, s.Cm)
        paper = TABLE5_PAPER[sid]
        print(f"System {sid}  (paper SMART={paper.smart:+.2f})  "
              f"T_COR={Tcor:.1f}  T_AR={Tar:.1f}")

        cor_recs = eval_heuristic(sid, "COR", Tcor,
                                   n_seeds=args.n_seeds, horizon=args.horizon)
        ar_recs = eval_heuristic(sid, "AR", Tar,
                                  n_seeds=args.n_seeds, horizon=args.horizon)
        records.extend(cor_recs)
        records.extend(ar_recs)
        cor_mean = statistics.mean(r.rate for r in cor_recs)
        ar_mean = statistics.mean(r.rate for r in ar_recs)
        print(f"  COR eval = {cor_mean:+.3f}  (paper {paper.cor:+.2f})")
        print(f"  AR  eval = {ar_mean:+.3f}  (paper {paper.ar:+.2f})")

        if not args.skip_smart:
            smart_recs = train_smart(
                sid,
                n_train_epochs=args.n_train_epochs,
                n_eval_epochs=args.n_eval_epochs,
                horizon=args.horizon,
                n_seeds=args.n_seeds,
                theta_tau_lr=args.theta_tau_lr,
                theta_tau_eps=args.theta_tau_eps,
            )
            records.extend(smart_recs)
            sm_mean = statistics.mean(r.rate for r in smart_recs)
            print(f"  SMART eval = {sm_mean:+.3f}  (paper {paper.smart:+.2f})")
        print()

    write_csv(records, csv_path)
    summary = summarise(records)
    write_markdown(summary, md_path,
                   n_train_epochs=args.n_train_epochs,
                   eval_horizon=args.horizon)
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print()
    with open(md_path) as f:
        print(f.read())
    return 0


if __name__ == "__main__":
    sys.exit(main())
