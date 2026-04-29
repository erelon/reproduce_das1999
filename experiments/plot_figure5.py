"""Reproduce Figure 5: sensitivity of maintenance/failure counts to Cm.

Sweeps the maintenance cost Cm over a range, computes the AR-optimal
threshold T*(Cm) for each value, evaluates it on the multi-product env,
and records how the number of preventive maintenances and forced repairs
vary with Cm (as in Das et al. 1999, Figure 5).

Usage
-----
    python experiments/plot_figure5.py
    python experiments/plot_figure5.py --system 1 --horizon 2000000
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
from das_smart.envs.multi_product import MultiProductParams, MultiProductPMEnv
from das_smart.heuristics import (
    ThresholdPolicy,
    ar_threshold,
    evaluate_threshold_policy,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Plot Figure 5 (sensitivity to Cm).")
    ap.add_argument("--system", type=int, default=1)
    ap.add_argument("--horizon", type=float, default=2_000_000.0)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--output", default="results/figure5.png")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    sys_id = args.system
    s = TABLE3_SYSTEMS[sys_id]

    # Cm sweep — centred around System 1's base Cm = 500, covering the paper's
    # Table 3 range (500–1200) and a bit below.
    Cm_values = [300, 400, 500, 550, 600, 650, 700, 750, 800, 900, 1000, 1100, 1200]

    n_maints, n_fails, t_stars, rates = [], [], [], []
    for Cm in Cm_values:
        # Build fresh params with overridden Cm.
        base = build_params(sys_id)
        # MultiProductParams is a plain dataclass (mutable), so direct assignment is OK.
        base.Cm = Cm

        T = ar_threshold(s.k, s.mu, s.mean_repair_time, s.mean_maintenance_time,
                         s.Cr, Cm)
        t_stars.append(T)
        policy = ThresholdPolicy(T=T, name=f"AR(Cm={Cm})")

        def _factory(p=base):
            return MultiProductPMEnv(params=p, horizon=args.horizon)

        res = evaluate_threshold_policy(_factory, policy,
                                        n_seeds=args.n_seeds, horizon=args.horizon)
        avg_nm = sum(res.n_maintenances) / len(res.n_maintenances)
        avg_nf = sum(res.n_failures) / len(res.n_failures)
        n_maints.append(avg_nm)
        n_fails.append(avg_nf)
        rates.append(res.avg_reward_rate)
        print(f"Cm={Cm:5d}  T*={T:6.1f}  maints={avg_nm:6.1f}  fails={avg_nf:6.1f}  "
              f"rate={res.avg_reward_rate:+.3f}")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(Cm_values, t_stars, marker="o")
    axes[0].set_xlabel("Maintenance cost Cm")
    axes[0].set_ylabel("AR threshold T*")
    axes[0].set_title("Optimal age threshold vs Cm")

    axes[1].plot(Cm_values, n_maints, marker="s", label="Maintenances", color="tab:blue")
    axes[1].plot(Cm_values, n_fails, marker="^", label="Failures", color="tab:red")
    axes[1].set_xlabel("Maintenance cost Cm")
    axes[1].set_ylabel("Count over horizon")
    axes[1].set_title("Maintenance & failure counts vs Cm")
    axes[1].legend()

    axes[2].plot(Cm_values, rates, marker="D", color="tab:green")
    axes[2].set_xlabel("Maintenance cost Cm")
    axes[2].set_ylabel("Avg reward rate")
    axes[2].set_title("AR reward rate vs Cm")

    fig.suptitle(f"Figure 5 — sensitivity to Cm, System {sys_id}")
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

