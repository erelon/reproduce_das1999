"""Overlay plot of the three rho-estimator trajectories during training.

For a representative system, plot rho_m vs decision-epoch for SMART,
Relaxed SMART, and Harmonic, with one panel per seed (or averaged).
Hypothesis (HANDOFF.md §7.4): SMART's trace is smoothest (cumulative
average), Relaxed SMART responds faster to regime shifts, Harmonic
differs under heavy-tailed sojourns.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from typing import List

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS)))
sys.path.insert(0, _ROOT)

from experiments.comparison.save_traces import RunRecord, load_all_runs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="results/comparison")
    ap.add_argument("--problem", choices=["single", "multi"], default="single")
    ap.add_argument("--system-id", type=int, default=1)
    ap.add_argument("--output", default="results/comparison/rho_traces.png")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="Seeds to overlay (default: all available).")
    args = ap.parse_args()

    recs = load_all_runs(args.input_dir)
    recs = [r for r in recs
            if r.problem_kind == args.problem
            and r.system_id == args.system_id
            and (args.seeds is None or r.seed in args.seeds)]
    if not recs:
        print(f"[err] no records match {args.problem}/sys{args.system_id}")
        return 1

    by_agent = defaultdict(list)
    for r in recs:
        by_agent[r.agent_name].append(r)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = {
        "SMART": "tab:blue",
        "RelaxedSMART": "tab:orange",
        "Harmonic": "tab:green",
        "WeightedHarmonic": "tab:red",
    }
    for agent, agent_recs in by_agent.items():
        for i, r in enumerate(agent_recs):
            if not r.rho_trace:
                continue
            xs = np.linspace(0, r.n_decision_epochs_train, len(r.rho_trace))
            label = agent if i == 0 else None
            ax.plot(xs, r.rho_trace,
                    color=colors.get(agent, None),
                    alpha=0.7, label=label, linewidth=1.0)

    ax.set_xlabel("decision epoch")
    ax.set_ylabel("ρ_m")
    ax.set_title(f"ρ trajectories — {args.problem} sys {args.system_id}")
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
