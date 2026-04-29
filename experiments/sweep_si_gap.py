"""TODO-3 gap analysis: sweep s_i choices and renewal_on_repair flag.

Runs COR and AR heuristic evaluation for each (s_i_choice, renewal_on_repair)
combination and compares against Table 5 paper values to identify the config
that best closes the gap.

Usage
-----
    python experiments/sweep_si_gap.py
    python experiments/sweep_si_gap.py --systems 1 2 3 --n-seeds 5
"""
from __future__ import annotations

import argparse
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS)
sys.path.insert(0, _ROOT)

from das_smart.configs.multi_product_table3 import (
    TABLE3_SYSTEMS,
    TABLE4_PRODUCTS,
    TABLE5_PAPER,
    build_params,
)
from das_smart.envs.multi_product import MultiProductPMEnv
from das_smart.heuristics import (
    ThresholdPolicy,
    ar_threshold,
    cor_threshold,
    evaluate_threshold_policy,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Sweep s_i / renewal_on_repair for TODO-3.")
    ap.add_argument("--systems", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--horizon", type=float, default=2_000_000.0)
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    # s_i strategies: each is a function from (S_i tuple) -> s_i tuple
    strategies = {
        "s_i=0":    lambda S: tuple(0 for _ in S),
        "s_i=S//2": lambda S: tuple(s // 2 for s in S),
        "s_i=S-1":  lambda S: tuple(max(0, s - 1) for s in S),
        "s_i=S-2":  lambda S: tuple(max(0, s - 2) for s in S),
    }

    renewal_modes = {
        "AR-renewal":   True,
        "COR-minimal":  False,
    }

    header = f"{'Sys':>4}  {'s_i strategy':>12}  {'renewal_on_repair':>18}  "
    header += f"{'COR rate':>10}  {'AR rate':>10}  {'Δ_COR':>8}  {'Δ_AR':>8}"
    print(header)
    print("-" * len(header))

    for sys_id in args.systems:
        s = TABLE3_SYSTEMS[sys_id]
        paper = TABLE5_PAPER[sys_id]
        S_i = tuple(p.S for p in TABLE4_PRODUCTS)
        T_cor = cor_threshold(s.k, s.mu, s.mean_repair_time, s.mean_maintenance_time)
        T_ar  = ar_threshold(s.k, s.mu, s.mean_repair_time, s.mean_maintenance_time,
                              s.Cr, s.Cm)

        for strat_name, si_fn in strategies.items():
            s_i = si_fn(S_i)
            for renewal_name, renewal in renewal_modes.items():
                params = build_params(sys_id, s_i=s_i, renewal_on_repair=renewal)

                def _factory(p=params):
                    return MultiProductPMEnv(params=p, horizon=args.horizon)

                cor_res = evaluate_threshold_policy(
                    _factory, ThresholdPolicy(T=T_cor, name="COR"),
                    n_seeds=args.n_seeds, horizon=args.horizon)
                ar_res  = evaluate_threshold_policy(
                    _factory, ThresholdPolicy(T=T_ar, name="AR"),
                    n_seeds=args.n_seeds, horizon=args.horizon)

                delta_cor = cor_res.avg_reward_rate - paper.cor
                delta_ar  = ar_res.avg_reward_rate  - paper.ar

                print(f"{sys_id:>4}  {strat_name:>12}  {renewal_name:>18}  "
                      f"{cor_res.avg_reward_rate:>+10.3f}  "
                      f"{ar_res.avg_reward_rate:>+10.3f}  "
                      f"{delta_cor:>+8.3f}  {delta_ar:>+8.3f}")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())

