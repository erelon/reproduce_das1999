"""Per-system bar chart: greedy-eval avg reward rate for each rho-estimator.

Reads the JSON records dumped by ``run_all.py`` and emits a PNG bar chart
with one cluster per (problem, system) and one bar per agent (SMART /
Relaxed SMART / Harmonic / WeightedHarmonic), with 3·sd error bars.
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS)))
sys.path.insert(0, _ROOT)

from experiments.comparison.save_traces import RunRecord, load_all_runs


def aggregate(records: List[RunRecord]
              ) -> Dict[Tuple[str, int], Dict[str, Tuple[float, float]]]:
    """Group records by (problem, system) → {agent: (mean, 3sd)}."""
    groups: Dict[Tuple[str, int], Dict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list))
    for rec in records:
        groups[(rec.problem_kind, rec.system_id)][rec.agent_name].append(
            rec.eval_rate)
    summary = {}
    for key, by_agent in groups.items():
        summary[key] = {}
        for agent, rates in by_agent.items():
            mean = statistics.mean(rates)
            sd = statistics.stdev(rates) if len(rates) > 1 else 0.0
            summary[key][agent] = (mean, 3.0 * sd)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="results/comparison",
                    help="Directory of RunRecord JSON files.")
    ap.add_argument("--output", default="results/comparison/bar_chart.png")
    ap.add_argument("--problem", choices=["single", "multi", "all"],
                    default="all")
    args = ap.parse_args()

    records = load_all_runs(args.input_dir)
    if not records:
        print(f"[err] no records in {args.input_dir}")
        return 1
    if args.problem != "all":
        records = [r for r in records if r.problem_kind == args.problem]

    summary = aggregate(records)
    if not summary:
        print("[err] no records after filtering")
        return 1

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    keys = sorted(summary.keys())
    agents = sorted({a for v in summary.values() for a in v})
    x = np.arange(len(keys))
    width = 0.8 / max(len(agents), 1)

    fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(keys)), 5))
    for i, agent in enumerate(agents):
        means = [summary[k].get(agent, (float("nan"), 0.0))[0] for k in keys]
        errs = [summary[k].get(agent, (float("nan"), 0.0))[1] for k in keys]
        ax.bar(x + i * width, means, width, yerr=errs, label=agent, capsize=3)

    ax.set_xticks(x + width * (len(agents) - 1) / 2)
    ax.set_xticklabels([f"{p[:1].upper()}{s}" for (p, s) in keys], rotation=0)
    ax.set_ylabel("Greedy-eval avg reward rate")
    ax.set_xlabel("System (S=single, M=multi)")
    ax.set_title("ρ-estimator comparison: SMART / Relaxed SMART / Harmonic")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
