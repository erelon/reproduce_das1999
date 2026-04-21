# reproduce-das1999

Reproduction of **Das, Gosavi, Mahadevan, Marchalleck (1999)**,
*Solving Semi-Markov Decision Problems Using Average Reward Reinforcement Learning*,
Management Science 45(4), using:

- [`smdpfier`](https://pypi.org/project/smdpfier/) for the SMDP wrapper layer.
- [`SMDP_Agents`](https://github.com/erelon/SMDP_Agents) for the SMART, Relaxed
  SMART and Harmonic R-learning agents.

See [`HANDOFF.md`](HANDOFF.md) for the full status report, verification
numbers, open items, and the planned comparison of SMART vs Relaxed SMART vs
Harmonic on the same environment settings.

## Quick start

```bash
pip install -r requirements.txt
git clone https://github.com/erelon/SMDP_Agents.git  # next to this repo, or as a submodule

# Smoke test the continuous-time DES env (no learning, sweeps fixed threshold policies).
python experiments/smoke_test_env.py

# Train SMART on paper's System 1 (3 seeds, 200k decision epochs each).
python experiments/smart_single_product_smoke.py
```

## Layout

```
das_smart/                   this package
  envs/single_product.py     continuous-time DES Gym env (Section 4.1)
  wrapper.py                 smdpfier helpers (single-primitive Options)
  train.py                   SMART loop, DCM schedule, greedy eval
experiments/                 runnable scripts
SMDP_Agents/                 (git clone separately) agents: SMART, RelaxedSMART, Harmonic, ...
```
