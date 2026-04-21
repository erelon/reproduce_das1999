"""Smoke test: SMART agent learns on System 1 of Table 1.

Paper reports optimal average reward 0.034 for this system. Our env-only
smoke test already hit 0.034 with a fixed N>=5 threshold, so we expect SMART
to converge near that value.
"""
import sys, os
_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS)
sys.path.insert(0, _ROOT)
# SMDP_Agents is a sibling directory; put its parent (not itself) on
# sys.path so 'from SMDP_Agents.agents import SMART' resolves as a
# PEP 420 namespace-package import.
sys.path.insert(0, os.path.dirname(_ROOT))

from das_smart import (
    SingleProductPMEnv, SingleProductParams,
    wrap_with_smdpfier, DCMSchedule, train_smart, evaluate_policy,
)
from SMDP_Agents.agents import SMART


def build_env_and_agent(params, horizon, seed):
    env = SingleProductPMEnv(params=params, horizon=horizon)
    smdp = wrap_with_smdpfier(env)
    # Option indices are 0 and 1. SMART needs its action_space as a list.
    agent = SMART(
        name="SMART",
        action_space=[0, 1],
        learning_rate=0.1,
        exploration_rate=0.1,
        rho_learning_rate=0.1,  # will get overwritten anyway (ratio estimator)
        seed=seed,
    )
    return env, smdp, agent


if __name__ == "__main__":
    # Paper system 1 parameters.
    p = SingleProductParams(
        gamma_demand=0.10, d=8.0, lam=0.80, k=8.0, mu=0.08,
        a=5.0, b=20.0, r=2.0, delta=0.01,
        S=3, s=2, Cd=1.0, Cr=5.0, Cm=2.0,
    )

    # DCM schedules per Fig. 2.
    lr_sched = DCMSchedule(theta_0=0.1, theta_tau=10_000.0)
    eps_sched = DCMSchedule(theta_0=0.1, theta_tau=10_000.0)

    N_EPOCHS = 200_000  # decision epochs
    HORIZON = 1e9       # effectively unbounded in wall time

    print(f"System 1: training SMART for {N_EPOCHS:,} decision epochs")
    print(f"Paper optimal average reward = 0.034\n")

    for seed in range(3):
        env, smdp, agent = build_env_and_agent(p, horizon=HORIZON, seed=seed)
        result = train_smart(
            smdp, agent,
            max_decision_epochs=N_EPOCHS,
            learning_rate_schedule=lr_sched,
            exploration_rate_schedule=eps_sched,
            seed=seed, log_every=10_000,
        )

        # Evaluate greedy policy on a fresh env.
        env2, smdp2, _ = build_env_and_agent(p, horizon=HORIZON, seed=seed + 1000)
        # Reuse the trained agent (with its learned q_table).
        eval_res = evaluate_policy(smdp2, agent,
                                   max_decision_epochs=50_000,
                                   seed=seed + 1000)

        print(f"seed={seed}: train_rate={result.avg_reward_rate:+.4f}  "
              f"eval_rate={eval_res.avg_reward_rate:+.4f}  "
              f"rho_final={result.rho_trace[-1] if result.rho_trace else float('nan'):+.4f}  "
              f"n_maint_eval={eval_res.n_maintenance_actions}")

        # Print learned policy (which N thresholds map to "maintain"?)
        print("  learned greedy policy:")
        q = agent.q_table
        # Inventory on rows, N on columns.
        for inv in range(p.inv_cap + 1):
            row = []
            for N in range(0, min(p.prod_count_cap + 1, 25)):
                key = (inv, N)
                if key in q:
                    best = max(q[key], key=q[key].get)
                    row.append("M" if best == 1 else ".")
                else:
                    row.append("?")
            print(f"    inv={inv}: {''.join(row)}")
        print()
