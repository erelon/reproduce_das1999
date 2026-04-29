"""Taguchi L8 fractional-factorial sensitivity analysis (Tables 6–7 of Das 1999).

Factors (4 factors, 2 levels each) — based on the multi-product problem:
  A: Cm   (preventive maintenance cost)         low=500,  high=1000
  B: mean maintenance time (via a, b bounds)    low=20,   high=40  (mean=30 vs 60 mid-range)
  C: Cr   (repair cost)                         low=3000, high=7000
  D: mean repair time (r/delta)                 low=25,   high=75

The L8 orthogonal array assigns factors A–D plus 3 interaction columns
(AB, AC, AD) so each factor appears at each level exactly 4 times.

For each of the 8 L8 rows, SMART is trained on the System 1 base env with
the overridden parameters, and the greedy-eval reward rate is recorded.
The main-effect sums of squares and a simple ANOVA ranking are printed and
saved to results/taguchi_l8_<timestamp>.csv.

Usage
-----
    python experiments/taguchi_l8.py                      # quick smoke
    python experiments/taguchi_l8.py --n-train 500000     # paper protocol
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import List

import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS)
sys.path.insert(0, _ROOT)

from das_smart.configs.multi_product_table3 import build_params, TABLE4_PRODUCTS
from das_smart.envs.multi_product import MultiProductParams
from das_smart.multi_product_training import train_multi_product
from das_smart.train import DCMSchedule


# ---------------------------------------------------------------------------
# Factor levels (two levels each, indexed 0=low, 1=high)
# ---------------------------------------------------------------------------

FACTOR_LEVELS = {
    "Cm":              [500.0,  1000.0],   # maintenance cost
    "mean_maint_time": [20.0,   60.0],     # midpoint of Uniform(a, a+range)
    "Cr":              [3000.0, 7000.0],   # repair cost
    "mean_repair_time": [25.0,  75.0],     # mean = r / delta  (we keep shape r=2, adjust delta)
}

FACTOR_NAMES = ["Cm", "mean_maint_time", "Cr", "mean_repair_time"]


# Standard L8 orthogonal array (columns 0–3 = A,B,C,D; cols 4–6 = AB,AC,AD).
# Each row is one experiment, each column is ±1 (-1 → level 0, +1 → level 1).
L8 = np.array([
    [-1, -1, -1, -1,  1,  1,  1],
    [-1, -1,  1,  1, -1, -1,  1],
    [-1,  1, -1,  1, -1,  1, -1],
    [-1,  1,  1, -1,  1, -1, -1],
    [ 1, -1, -1,  1,  1, -1, -1],
    [ 1, -1,  1, -1, -1,  1, -1],
    [ 1,  1, -1, -1, -1, -1,  1],
    [ 1,  1,  1,  1,  1,  1,  1],
], dtype=float)  # shape (8, 7)


def level_index(sign: float) -> int:
    """Convert L8 sign (-1 or +1) to factor level index (0 or 1)."""
    return 0 if sign < 0 else 1


def build_l8_params(row: np.ndarray) -> MultiProductParams:
    """Build MultiProductParams from one L8 row (columns 0–3 = A,B,C,D)."""
    Cm = FACTOR_LEVELS["Cm"][level_index(row[0])]
    mean_maint = FACTOR_LEVELS["mean_maint_time"][level_index(row[1])]
    Cr = FACTOR_LEVELS["Cr"][level_index(row[2])]
    mean_repair = FACTOR_LEVELS["mean_repair_time"][level_index(row[3])]

    # Convert mean_maint back to Uniform(a, b) with same range width = 20.
    a = mean_maint - 10.0
    b = mean_maint + 10.0
    # Convert mean_repair to Gamma rate: mean = r / delta → delta = r / mean.
    r = 2.0
    delta = r / mean_repair

    base = build_params(1)  # System 1 base topology
    base.Cm = Cm
    base.Cr = Cr
    base.a = a
    base.b = b
    base.r = r
    base.delta = delta
    return base


@dataclass
class L8RunRecord:
    row_idx: int
    Cm: float
    mean_maint_time: float
    Cr: float
    mean_repair_time: float
    seed: int
    eval_rate: float
    wall_seconds: float


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Taguchi L8 sensitivity analysis for Das et al. 1999.")
    ap.add_argument("--n-train", type=int, default=50_000,
                    help="Training epochs per L8 run (default 50k = smoke).")
    ap.add_argument("--n-eval", type=int, default=20_000)
    ap.add_argument("--n-seeds", type=int, default=3,
                    help="Seeds per L8 row (averaged).")
    ap.add_argument("--output-dir", default="results")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(args.output_dir, f"taguchi_l8_{stamp}.csv")

    from SMDP_Agents.agents import SMART

    print(f"Taguchi L8: {args.n_train:,} train epochs × {args.n_seeds} seeds per row")
    print(f"Factors: {FACTOR_NAMES}\n")

    records: List[L8RunRecord] = []
    row_means: List[float] = []

    for row_idx, row in enumerate(L8):
        params = build_l8_params(row)
        levels = [level_index(row[j]) for j in range(4)]
        vals = {n: FACTOR_LEVELS[n][lv] for n, lv in zip(FACTOR_NAMES, levels)}
        print(f"Row {row_idx+1}/8: {vals}")

        seed_rates = []
        for seed in range(args.n_seeds):
            t0 = time.perf_counter()
            result = train_multi_product(
                params=params,
                agent_cls=SMART,
                n_train_epochs=args.n_train,
                n_eval_epochs=args.n_eval,
                seed=seed,
                lr_sched=DCMSchedule(theta_0=0.1, theta_tau=1e11),
                eps_sched=DCMSchedule(theta_0=0.1, theta_tau=1e11),
            )
            elapsed = time.perf_counter() - t0
            seed_rates.append(result.eval_rate)
            records.append(L8RunRecord(
                row_idx=row_idx,
                Cm=params.Cm, mean_maint_time=0.5 * (params.a + params.b),
                Cr=params.Cr, mean_repair_time=params.r / params.delta,
                seed=seed, eval_rate=result.eval_rate,
                wall_seconds=elapsed,
            ))
        row_mean = float(np.mean(seed_rates))
        row_means.append(row_mean)
        print(f"  → mean eval rate: {row_mean:+.4f}")

    # ANOVA: main-effect sum of squares for each factor (columns 0–3 of L8).
    y = np.array(row_means)
    grand_mean = float(np.mean(y))
    print(f"\nGrand mean: {grand_mean:+.4f}")
    print("\n--- Main-effect analysis (factor means) ---")
    print(f"{'Factor':<20} {'Level-0 mean':>14} {'Level-1 mean':>14} {'Δ (effect)':>12}")
    factor_effects = []
    for j, name in enumerate(FACTOR_NAMES):
        signs = L8[:, j]
        low_mean = float(np.mean(y[signs < 0]))
        high_mean = float(np.mean(y[signs > 0]))
        delta = high_mean - low_mean
        factor_effects.append((name, low_mean, high_mean, delta))
        print(f"  {name:<18} {low_mean:>+14.4f} {high_mean:>+14.4f} {delta:>+12.4f}")

    # SS per factor
    print("\n--- Sum-of-squares (SS) ranking ---")
    ss_list = []
    for name, low_mean, high_mean, delta in factor_effects:
        # SS = n/4 * delta^2  (n=8 rows, each factor level has 4 observations)
        ss = 8 / 4 * delta ** 2
        ss_list.append((ss, name))
    ss_list.sort(reverse=True)
    total_ss = sum(ss for ss, _ in ss_list)
    for ss, name in ss_list:
        print(f"  {name:<20} SS={ss:.4f}  ({100*ss/max(total_ss,1e-12):.1f}%)")

    # Write CSV
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_idx", "Cm", "mean_maint_time", "Cr", "mean_repair_time",
                    "seed", "eval_rate", "wall_seconds"])
        for r in records:
            w.writerow([r.row_idx, r.Cm, r.mean_maint_time, r.Cr, r.mean_repair_time,
                        r.seed, f"{r.eval_rate:.4f}", f"{r.wall_seconds:.2f}"])
    print(f"\nWrote {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

