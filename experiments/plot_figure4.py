"""Reproduce Figure 4: SMART learning curve + AR/COR baselines (multi-product).

Runs SMART training on System 1 for a configurable number of epochs,
records the running-average reward rate (rate_trace), and overlays the
AR and COR analytic baselines computed via evaluate_threshold_policy.

Usage
-----
    python experiments/plot_figure4.py
    python experiments/plot_figure4.py --system 1 --n-train-epochs 500000
"""
from __future__ import annotations

import argparse
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS)
sys.path.insert(0, _ROOT)

import matplotlib.pyplot as plt

from das_smart.configs.multi_product_table3 import TABLE3_SYSTEMS, build_params
from das_smart.envs.multi_product import MultiProductPMEnv
from das_smart.heuristics import (
    ThresholdPolicy,
    ar_threshold,
    cor_threshold,
    evaluate_threshold_policy,
)
from das_smart.multi_product_training import train_multi_product
from das_smart.train import DCMSchedule


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Plot Figure 4 (SMART learning curve).")
    ap.add_argument("--system", type=int, default=1,
                    help="System ID (default 1).")
    ap.add_argument("--n-train-epochs", type=int, default=200_000)
    ap.add_argument("--n-eval-epochs", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizon", type=float, default=5_000_000.0)
    ap.add_argument("--output", default="results/figure4.png")
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    sys_id = args.system
    s = TABLE3_SYSTEMS[sys_id]
    params = build_params(sys_id)

    # Compute AR and COR analytic thresholds
    T_ar = ar_threshold(s.k, s.mu, s.mean_repair_time, s.mean_maintenance_time,
                        s.Cr, s.Cm)
    T_cor = cor_threshold(s.k, s.mu, s.mean_repair_time, s.mean_maintenance_time)
    print(f"System {sys_id}: T_AR={T_ar:.1f}  T_COR={T_cor:.1f}")

    # Evaluate AR and COR baselines via simulation
    def _factory_ar():
        return MultiProductPMEnv(params=build_params(sys_id), horizon=args.horizon)

    def _factory_cor():
        # COR assumes minimal repair — use renewal_on_repair=False
        return MultiProductPMEnv(params=build_params(sys_id, renewal_on_repair=False),
                                 horizon=args.horizon)

    print("Evaluating AR baseline ...")
    ar_res = evaluate_threshold_policy(_factory_ar, ThresholdPolicy(T=T_ar, name="AR"),
                                       n_seeds=3, horizon=args.horizon)
    ar_rate = sum(r / t for r, t in zip(ar_res.total_rewards, ar_res.total_times)
                  if t > 0) / len(ar_res.total_times)

    print("Evaluating COR baseline ...")
    cor_res = evaluate_threshold_policy(_factory_cor, ThresholdPolicy(T=T_cor, name="COR"),
                                        n_seeds=3, horizon=args.horizon)
    cor_rate = sum(r / t for r, t in zip(cor_res.total_rewards, cor_res.total_times)
                   if t > 0) / len(cor_res.total_times)

    print(f"AR  baseline rate = {ar_rate:+.3f}")
    print(f"COR baseline rate = {cor_rate:+.3f}")

    # Train SMART and collect rate_trace
    from SMDP_Agents.agents import SMART

    log_every = max(1, args.n_train_epochs // 100)
    print(f"Training SMART for {args.n_train_epochs:,} epochs (log every {log_every}) ...")
    result = train_multi_product(
        params=params,
        agent_cls=SMART,
        n_train_epochs=args.n_train_epochs,
        n_eval_epochs=args.n_eval_epochs,
        seed=args.seed,
        horizon=args.horizon,
        lr_sched=DCMSchedule(theta_0=0.1, theta_tau=1e11),
        eps_sched=DCMSchedule(theta_0=0.1, theta_tau=1e11),
        log_every=log_every,
    )
    print(f"SMART eval rate   = {result.eval_rate:+.3f}")

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4))
    x = [(i + 1) * log_every for i in range(len(result.rate_trace))]
    ax.plot(x, result.rate_trace, label="SMART (running rate)", linewidth=1.5)
    ax.axhline(ar_rate, linestyle="--", color="tab:green", label=f"AR baseline ({ar_rate:+.3f})")
    ax.axhline(cor_rate, linestyle=":", color="tab:orange", label=f"COR baseline ({cor_rate:+.3f})")
    ax.set_xlabel("Decision epochs (training)")
    ax.set_ylabel("Average reward rate")
    ax.set_title(f"Figure 4 — SMART learning curve, System {sys_id}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

