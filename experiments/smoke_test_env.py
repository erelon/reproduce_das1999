"""Smoke test: run the env with never-maintain and always-maintain baselines."""
import sys, os
_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS)
sys.path.insert(0, _ROOT)

from das_smart.envs.single_product import SingleProductPMEnv, SingleProductParams


def run_policy(params, policy_fn, horizon, seed):
    env = SingleProductPMEnv(params=params, horizon=horizon)
    obs, info = env.reset(seed=seed)
    total_reward = 0.0
    total_time = 0.0
    n_steps = 0
    n_maint = 0
    n_repair_reward_events = 0
    while True:
        a = policy_fn(obs)
        if a == 1:
            n_maint += 1
        obs, r, term, trunc, info = env.step(a)
        total_reward += r
        total_time += info["sojourn_time"]
        n_steps += 1
        if term or trunc:
            break
    return {
        "avg_reward_rate": total_reward / total_time if total_time > 0 else 0,
        "total_time": total_time,
        "n_decision_epochs": n_steps,
        "n_maint": n_maint,
    }


if __name__ == "__main__":
    # Paper's system 1 parameters (Table 1).
    p = SingleProductParams(
        gamma_demand=0.10, d=8.0, lam=0.80, k=8.0, mu=0.08,
        a=5.0, b=20.0, r=2.0, delta=0.01,
        S=3, s=2, Cd=1.0, Cr=5.0, Cm=2.0,
    )
    H = 200_000.0

    print("System 1: (k,mu)=(8, 0.08)  mean time-to-failure = 100")
    print(f"  Paper optimal average reward = 0.034")
    print()

    for N_thresh in (None, 1, 3, 5, 8, 10, 15, 20, 30):
        if N_thresh is None:
            name = "never maintain  "
            policy = lambda obs: 0
        else:
            name = f"maint if N>={N_thresh:<3d}"
            policy = lambda obs, N=N_thresh: 1 if obs[1] >= N else 0

        rewards = []
        for seed in range(5):
            out = run_policy(p, policy, H, seed=seed)
            rewards.append(out["avg_reward_rate"])
        import statistics
        mu = statistics.mean(rewards)
        sd = statistics.stdev(rewards) if len(rewards) > 1 else 0
        print(f"  {name}  mean rate = {mu:+.4f}   (sd={sd:.4f})")
