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
from concurrent.futures import ProcessPoolExecutor, as_completed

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


def _compute_s_i(strat_name, S_i):
    if strat_name == "s_i=0":
        return tuple(0 for _ in S_i)
    elif strat_name == "s_i=S//2":
        return tuple(s // 2 for s in S_i)
    elif strat_name == "s_i=S-1":
        return tuple(max(0, s - 1) for s in S_i)
    elif strat_name == "s_i=S-2":
        return tuple(max(0, s - 2) for s in S_i)
    raise ValueError(strat_name)


STRATEGY_NAMES = ["s_i=0", "s_i=S//2", "s_i=S-1", "s_i=S-2"]

RENEWAL_MODES = {
    "AR-renewal":   True,
    "COR-minimal":  False,
}


def _eval_combo(sys_id, strat_name, renewal_name, renewal, horizon, n_seeds):
    s = TABLE3_SYSTEMS[sys_id]
    S_i = tuple(p.S for p in TABLE4_PRODUCTS)
    s_i = _compute_s_i(strat_name, S_i)
    T_cor = cor_threshold(s.k, s.mu, s.mean_repair_time, s.mean_maintenance_time)
    T_ar  = ar_threshold(s.k, s.mu, s.mean_repair_time, s.mean_maintenance_time,
                          s.Cr, s.Cm)
    params = build_params(sys_id, s_i=s_i, renewal_on_repair=renewal)

    def _factory(p=params):
        return MultiProductPMEnv(params=p, horizon=horizon)

    cor_res = evaluate_threshold_policy(
        _factory, ThresholdPolicy(T=T_cor, name="COR"),
        n_seeds=n_seeds, horizon=horizon, params=params)
    ar_res  = evaluate_threshold_policy(
        _factory, ThresholdPolicy(T=T_ar, name="AR"),
        n_seeds=n_seeds, horizon=horizon, params=params)
    paper = TABLE5_PAPER[sys_id]
    delta_cor = cor_res.avg_reward_rate - paper.cor
    delta_ar  = ar_res.avg_reward_rate  - paper.ar
    return (sys_id, strat_name, renewal_name,
            cor_res.avg_reward_rate, ar_res.avg_reward_rate,
            delta_cor, delta_ar)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Sweep s_i / renewal_on_repair for TODO-3.")
    ap.add_argument("--systems", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--horizon", type=float, default=2_000_000.0)
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    header = f"{'Sys':>4}  {'s_i strategy':>12}  {'renewal_on_repair':>18}  "
    header += f"{'COR rate':>10}  {'AR rate':>10}  {'Δ_COR':>8}  {'Δ_AR':>8}"
    print(header)
    print("-" * len(header))

    # Build all combos and run in parallel
    combos = []
    for sys_id in args.systems:
        for strat_name in STRATEGY_NAMES:
            for renewal_name, renewal in RENEWAL_MODES.items():
                combos.append((sys_id, strat_name, renewal_name, renewal))

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        futures = {
            pool.submit(_eval_combo, c[0], c[1], c[2], c[3],
                        args.horizon, args.n_seeds): c
            for c in combos
        }
        results = []
        for f in as_completed(futures):
            results.append(f.result())

    # Sort and print
    results.sort(key=lambda x: (x[0], x[1], x[2]))
    for sys_id, strat_name, renewal_name, cor_rate, ar_rate, delta_cor, delta_ar in results:
        print(f"{sys_id:>4}  {strat_name:>12}  {renewal_name:>18}  "
              f"{cor_rate:>+10.3f}  {ar_rate:>+10.3f}  "
              f"{delta_cor:>+8.3f}  {delta_ar:>+8.3f}")
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())

