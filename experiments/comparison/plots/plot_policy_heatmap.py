"""Policy disagreement heatmap (single-product only, tabular).

For a chosen system, train each tabular agent (SMART, Relaxed, Harmonic)
once with a fixed seed, then visualise where their greedy actions disagree
across the (inventory, production_count) grid.
"""
from __future__ import annotations

import argparse
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(_ROOT))

import numpy as np

from das_smart.configs.single_product_table1 import build_params
from das_smart.envs.single_product import SingleProductPMEnv
from das_smart.train import DCMSchedule, train_smart
from das_smart.wrapper import wrap_with_smdpfier

from experiments.comparison.agents_factory import (
    AGENT_NAMES,
    AgentSpec,
    build_tabular_agent,
)


def train_one(*, system_id: int, agent_name: str, seed: int,
              n_train_epochs: int, theta_tau: float = 10_000.0):
    spec = AgentSpec(name=agent_name)
    params = build_params(system_id)
    env = SingleProductPMEnv(params=params, horizon=1_000_000.0)
    smdp = wrap_with_smdpfier(env)
    agent = build_tabular_agent(spec, seed=seed)
    train_smart(
        smdp, agent,
        max_decision_epochs=n_train_epochs,
        learning_rate_schedule=DCMSchedule(0.1, theta_tau),
        exploration_rate_schedule=DCMSchedule(0.1, theta_tau),
        seed=seed,
    )
    return agent


def policy_grid(agent, *, inv_cap: int, prod_count_cap: int) -> np.ndarray:
    """Greedy action for every (inv, N) cell. Unknown cells default to 0."""
    grid = np.zeros((inv_cap + 1, prod_count_cap + 1), dtype=int)
    for inv in range(inv_cap + 1):
        for n in range(prod_count_cap + 1):
            state = (inv, n)
            if state in agent.q_table:
                grid[inv, n] = agent.eval(state)
    return grid


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system-id", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train-epochs", type=int, default=200_000)
    ap.add_argument("--theta-tau", type=float, default=10_000.0)
    ap.add_argument("--output", default="results/comparison/policy_heatmap.png")
    args = ap.parse_args()

    params = build_params(args.system_id)
    inv_cap = params.inv_cap
    pc_cap = min(params.prod_count_cap, 30)

    agent_names = ("SMART", "RelaxedSMART", "Harmonic")
    grids = {}
    for an in agent_names:
        print(f"training {an}...")
        agent = train_one(system_id=args.system_id, agent_name=an,
                          seed=args.seed,
                          n_train_epochs=args.n_train_epochs,
                          theta_tau=args.theta_tau)
        grids[an] = policy_grid(agent, inv_cap=inv_cap, prod_count_cap=pc_cap)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(agent_names) + 1,
                              figsize=(4 * (len(agent_names) + 1), 4))

    for ax, an in zip(axes[:-1], agent_names):
        ax.imshow(grids[an], aspect="auto", cmap="binary",
                  origin="lower", vmin=0, vmax=1)
        ax.set_title(f"{an}: 1=maintain")
        ax.set_xlabel("production count N")
        ax.set_ylabel("inventory")

    # Disagreement: count of agents disagreeing with majority per cell.
    stack = np.stack(list(grids.values()), axis=0)
    disagree = stack.std(axis=0)
    axes[-1].imshow(disagree, aspect="auto", cmap="hot", origin="lower")
    axes[-1].set_title("disagreement (sd across agents)")
    axes[-1].set_xlabel("production count N")
    axes[-1].set_ylabel("inventory")
    fig.tight_layout()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
