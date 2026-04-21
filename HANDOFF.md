# Reproducing Das et al. (1999) + Extending to Relaxed SMART and Harmonic — Handoff

**To the next agent**: you have this file and the Das et al. 1999 paper in your
context. You do **not** have the prior conversation. Everything you need to
continue is captured here: what was built, why specific design choices were
made, what still needs to be done, and how to run the planned comparison of
SMART vs Relaxed SMART vs Harmonic on the same environment settings.

This work is preparation for a journal submission on Harmonic R-Learning for
SMDPs (extension of a workshop paper by the repo owner, Erel). The benchmark
in Das et al. 1999 is the canonical average-reward SMDP testbed and gives the
comparison its reference values.

---

## 1. The paper in one paragraph

Das, Gosavi, Mahadevan, Marchalleck (1999), *Solving Semi-Markov Decision
Problems Using Average Reward Reinforcement Learning*, **Management Science**
45(4), 560–574, introduces **SMART** — a model-free, average-reward Q-learning
variant for SMDPs. The update rule is:

$$R_{\text{new}}(i,a) \leftarrow (1-\alpha_m) R_{\text{old}}(i,a) + \alpha_m \left\{ r_{\text{imm}}(i,j,a) - g_m \tau(i,j,a) + \max_b R_{\text{old}}(j,b) \right\}$$

where $g_m = \sum_k r_{\text{imm}}(X_k,X_{k+1},A_k) / \sum_k \tau(X_k,X_{k+1},A_k) = c_m / t_m$ (eq. 8
of the paper). They benchmark on a preventive-maintenance production-inventory
problem — single-product (Section 4.1, Tables 1–2, exact optimal available) and
five-product (Section 4.2, Tables 3–5, compared against COR and AR heuristics).

**Key terminology that matters for the journal paper extension**:

- **Ratio rate**: $\mathbb{E}[\sum r] / \mathbb{E}[\sum \tau]$ — the renewal-reward form.
- **Time rate**:  $\mathbb{E}[\sum r / \sum \tau]$ — the expected per-transition-window rate.

These two quantities coincide under stationarity and diverge under
non-stationarity. The production-inventory env is naturally non-stationary
whenever failures/repairs/maintenances happen, which makes it a good
testbed for distinguishing estimators. SMART, Relaxed SMART, and Harmonic
differ in which quantity their $\rho$ estimate targets — see §6 for the
comparison plan.

---

## 2. Current repo layout

```
reproduce-das1999/
├── README.md                  short orientation
├── HANDOFF.md                 this file
├── requirements.txt
├── .gitignore
├── das_smart/
│   ├── __init__.py
│   ├── envs/
│   │   ├── __init__.py
│   │   └── single_product.py  continuous-time DES env, Section 4.1   ✅ DONE, verified
│   ├── wrapper.py             smdpfier helper — single-primitive Options
│   └── train.py               SMART training loop, DCM schedule, greedy eval
└── experiments/
    ├── smoke_test_env.py                    env-only baseline sweep
    └── smart_single_product_smoke.py        SMART learning demo (3 seeds)
```

**SMDP_Agents is NOT in this repo.** It is assumed to be cloned as a sibling
directory:

```
parent/
├── reproduce-das1999/         this repo
└── SMDP_Agents/                git clone https://github.com/erelon/SMDP_Agents
```

After cloning, the two repos live side by side. Upstream `SMDP_Agents` on
`main` is ready to use as-is; see §5 for the bug-fix that was merged and
why no local patch is needed anymore.

---

## 3. What was done — design decisions that are locked in

### 3.1 Mapping Das 1999 onto `smdpfier`

`smdpfier` models duration as integer ticks: 1 primitive action = 1 tick, and
an Option's duration = number of primitives executed. Das 1999 is
continuous-time with Gamma/Uniform/Exponential sojourns, where decision
epochs are triggered by stochastic **events**, not by ticks.

**Resolution (do not change without strong reason):** the underlying Gym env
handles the entire discrete-event simulation between decision epochs itself,
inside a single call to `env.step(a)`. It returns the real continuous-time
sojourn in `info["sojourn_time"]`. Each SMDP action becomes a **single-primitive
Option** (`Option([a], ...)`). The training loop passes the real sojourn from
`info` — not `smdpfier`'s integer `k_exec` — to `agent.learn(state, action,
reward, next_state, time)`. See `das_smart/wrapper.py` and `das_smart/train.py`.

This preserves Das's semantics exactly while still using `smdpfier` for:
- The Gym-compatible Option dispatch and action-space plumbing.
- State-dependent action masking via the dynamic `options_provider`
  (relevant when the multi-product env is built: some actions are only
  valid in some states).

### 3.2 Single-product env (`das_smart/envs/single_product.py`)

A continuous-time discrete-event simulator. The key decisions:

| Decision | Choice | Rationale |
|---|---|---|
| State seen by agent | `(inventory, production_count_since_last_renewal)` | Matches the paper's policy form: *"If inventory is i and production count is at least $N_i$, then maintain"* (Section 4.1). |
| What resets production count | Both preventive maintenance **and** repair | The paper gives a single $N_i$ threshold policy; this only makes sense if both events renew the machine. The paper says maintenance "resets the system age to zero" (Section 4.2.3) and does not contradict this for repair. |
| Action semantics | `0 = continue`, `1 = maintain` | Decision epoch is only at part-production completion (Section 4.1). |
| Vacation semantics | Frozen time-to-failure clock | Paper: *"During its vacation, the system stays in cold standby mode and does not age or fail."* The env preserves `failure_remaining` across vacation, not resampled. |
| Time-to-failure accumulation | Decremented by each part's realised production time | The machine accumulates uptime across parts until failure; this is the only interpretation that matches "time between machine failures". |
| Production–failure race | Pick min, schedule only that event; re-race on renewal | Standard DES technique. |
| State caps for tabular RL | `inv_cap = S`, `prod_count_cap = 40` | Large enough that the cap is rarely hit for System 1 parameters ($\mathbb{E}[\text{time to failure}] \approx 100$, typical N at failure 5–15). **Revisit for other systems** (e.g., System 2 has $\mathbb{E}[\tau_\text{failure}] = 1000$, so N can grow much larger before failure — may need a higher cap). |

**Verification**: with a fixed threshold policy `maintain if N ≥ 5`, the env
returns an average reward rate of **0.0343** on System 1, matching the
paper's reported optimal of **0.034** to three decimals. See
`experiments/smoke_test_env.py`.

### 3.3 SMART training loop (`das_smart/train.py`)

- Reads `info["sojourn_time"]` and passes it as the `time` argument to
  `agent.learn(...)`. **Do not use `info["smdp"]["duration"]`** — that's the
  integer `k_exec` from `smdpfier` (always 1 here).
- Applies the Darken–Chang–Moody (DCM) search-then-converge schedule from
  Figure 2 of the paper:

  $$\theta_m = \frac{\theta_0}{1 + u}, \quad u = \frac{m^2}{\theta_\tau + m}$$

  by mutating `agent.learning_rate` and `agent.exploration_rate` in place
  each step. The SMDP_Agents base classes don't apply DCM internally.
- `evaluate_policy(...)` runs the greedy (zero-exploration) policy on a
  fresh seed without any learning, which is what Table 2's "mean ± 3·std"
  columns represent ("After training, the weights of the neural nets were
  fixed, and the simulation was rerun").

### 3.4 DCM parameters used so far

`θ₀ = 0.1, θ_τ = 10,000` for both learning rate and exploration rate.
The paper gives `θ₀ = 0.1` and `θ_τ = 10¹¹` for the multi-product problem
(Section 4.2.2). For single-product, the paper doesn't state values. If
the single-product gap (§4) isn't closed, try smaller `θ_τ` (faster
decay).

---

## 4. Verification status

### System 1 (paper's Table 2 row 1, optimal = 0.034)

| Source | Avg reward rate |
|---|---|
| Paper (exact, from SMDP model) | **0.034** |
| Paper (SMART, mean of 40 runs × 1M time units) | 0.033 ± 1.25e-3 |
| **My env** with fixed `N ≥ 5` threshold (5 seeds, 200k time units each) | **0.0343** ± 0.0006 |
| **My SMART** greedy eval after 200k decision epochs (3 seeds) | 0.0314, 0.0316, 0.0324 |

The env is effectively exact. **SMART converges but leaves ~0.002 on the
table** relative to the env's best fixed policy — this is a known gap to
close. Likely causes in decreasing order of likelihood:

1. **Not enough training**: the paper's successful runs ran 1M+ time units
   (≈ 100k decision epochs at this system's rate) *per seed*, with 40 seeds
   averaged. I ran 200k decision epochs × 3 seeds.
2. **DCM `θ_τ` too large**: exploration decays too slowly, so the greedy
   policy at eval time is still noisy.
3. **The learned policy has "holes"** (you can see `.M.M.` alternation in
   the greedy policy printouts) — suggests insufficient visits to certain
   (inv, N) cells combined with inconsistent tiebreaking.

The next agent should first confirm the env by running
`experiments/smoke_test_env.py` and seeing 0.0343 for System 1, then focus
on training hyperparameters before touching anything else.

---

## 5. Bug in `SMDP_Agents` — already fixed upstream

**Status (April 21, 2026): fixed on `main` of `SMDP_Agents` in PR #1
(commit `2b9bbc8`, "Remove ContinuousQLearning debug q_table history
fields"). If you cloned `SMDP_Agents` after that date you have the fix;
no local patch needed.**

For context, the bug was in
`SMDP_Agents/agents/q_learning.py::ContinuousQLearning.update_table`:
two hard-coded debug lines crashed on any env whose state keys aren't
the literal string `"s1"` with actions `0, 1`:

```python
self.q_table_past_a.append(self.q_table["s1"][0])
self.q_table_past_b.append(self.q_table["s1"][1])
```

The upstream fix removes those lines (along with the `q_table_past_a`
/ `q_table_past_b` initialisations). The `(inv, N)`-tuple state keys
used by the single-product env here would have tripped the crash.

---

## 6. What remains — prioritized TODO

The single-product reproduction is ~80% done. The multi-product reproduction
is ~0% done. The Harmonic comparison depends on both being in place. The
priorities reflect that ordering.

### P0 — Finish single-product reproduction (§4.1 of the paper, Table 2)

**Goal**: reproduce all 9 rows of Table 2 within the paper's reported error
bars, i.e. the greedy SMART policy's avg reward rate should be within 3·std
of the paper's numbers.

**Steps**:

1. Close the ~0.002 gap on System 1 (see §4). Suggested first tries:
   - Train for 1M+ decision epochs per seed.
   - Try `DCMSchedule(theta_0=0.1, theta_tau=50_000)` (faster decay).
   - Confirm by running `evaluate_policy` with 100k-epoch eval horizon
     instead of 50k.
2. Once System 1 matches, parametrize the 9 systems from Table 1 in a
   `configs/single_product_table1.py` and run a sweep (40 seeds × 1M time
   units, matching the paper). Report mean ± 3·std per system.
3. Check that `prod_count_cap=40` is sufficient for Systems 2 and 8
   (these have much longer mean time-to-failure). If not, bump the cap.

**Acceptance**: a script `experiments/reproduce_table2.py` that runs all 9
systems and emits a markdown or CSV table comparable to the paper's Table 2.

### P1 — Multi-product env (§4.2 of the paper)

Build `das_smart/envs/multi_product.py` as a continuous-time DES for the
5-product inventory system (Figure 3 of the paper).

**State**: 8-tuple = (5 buffer levels, machine age since last renewal,
operating status ∈ {vacation, working, maintenance, repair}, current
product type). State space ≈ $7 \times 10^7 \times |\mathbb{R}^+|$.

**Events**: demand arrival per product (Poisson rate γᵢ), production
completion, failure, repair completion, maintenance completion.

**Decision epochs** (all events except demand arrivals, per Section 4.2.2):
- At production completion: decide between "continue producing" (possibly
  switching product type per the service policy) and "start maintenance".
- At repair/maintenance completion: decide what to produce next.

**Service policy** (Section 4.2): machine produces product type i until
buffer i reaches Sᵢ; then switches to the lowest-indexed product with
buffer ≤ sⱼ; if none, takes a vacation.

**Reward**: per-product unit reward on satisfied demand (Table 4) minus
repair/maintenance fixed costs.

### P2 — Function approximation for multi-product

The 10¹¹-state problem requires function approximation. Use the
`DeepQWrapper` from SMDP_Agents:

```python
from agents import SMART, DeepQWrapper
import torch.nn as nn

net = nn.Sequential(
    nn.Linear(41, 64), nn.ReLU(),
    nn.Linear(64, 64), nn.ReLU(),
    nn.Linear(64, 2)  # 2 SMDP actions: resume / maintain
)
base = SMART(name="SMART", action_space=[0, 1], ...)
agent = DeepQWrapper(base, net, replay_buffer_size=None, target_update_freq=None)
```

The paper uses a **thermometer encoding** with 41 input units (Section
4.2.2): 4 units per buffer (3 "on" in equally sized steps, 1 for overflow),
and 21 units for machine age (bucket width 30, last unit handles overflow
beyond 600). Implement this encoding in `das_smart/encoding.py` so it can
be reused across SMART / Relaxed SMART / Harmonic.

### P3 — COR and AR heuristics (§4.2.3)

Implement both as pure-Python decision rules that the evaluation harness
can swap in instead of an SMART agent. Both compute a threshold `T` that
the running machine age is compared against.

- **COR** (Gertsbakh 1976): maximize `T / CT` where
  `CT = T + k·T_r + T_m`, `k = F(T) / (1 − F(T))`.
- **AR** (renewal-reward, the paper derives it in §4.2.3): minimize
  `EC / CT` where `CT = ∫₀ᵀ (x+T_r)f(x)dx + ∫_T^∞ (T+T_m)f(x)dx`,
  `EC = P(X>T)·C_m + P(X<T)·C_r`. Solve numerically (scipy.optimize
  `minimize_scalar` is fine).

**Acceptance**: `experiments/reproduce_table5.py` produces a table with
COR, AR, and SMART columns per-system matching Table 5 signs and rough
magnitudes.

### P4 — Figure 4 (learning curve) and Figure 5 (sensitivity)

- Figure 4 top: SMART learning curve over simulation time (x-axis =
  simulation time, y-axis = running average reward rate = $c_m / t_m$).
  Already logged in `TrainResult.rate_trace`; just plot it.
- Figure 4 bottom: three lines (SMART fixed, AR, COR) on the same axes.
- Figure 5: sensitivity to maintenance cost (three sub-plots: total
  maintenance actions, total failures, total vacation time vs
  maintenance cost).

### P5 — Sensitivity analysis via L8 Taguchi array (§4.2.5)

Run the 8-row fractional-factorial design over {maintenance cost,
maintenance time, repair cost, repair time} at two levels each (Table 6),
and reproduce the ANOVA table (Table 7). `scipy.stats.f_oneway` plus
manual sum-of-squares computation on the L8 array is enough.

---

## 7. The comparison plan — SMART vs Relaxed SMART vs Harmonic

**This is the extension that matters for Erel's journal paper.** Once the
reproduction is in place, running the other two agents on the *same*
environments, seeds, and schedules is mostly plumbing.

### 7.1 The three agents (all in `SMDP_Agents/agents/`)

All three are average-reward Q-learning variants that differ only in how
they estimate $\rho$ (the "gain" estimate that is subtracted from
`reward - rho * time` in the TD target). All inherit from
`ContinuousRLearning`, which supplies `set_target(reward, time, next_q)
= (reward - rho*time) + next_q`.

| Agent | $\rho$ update | Mechanical description |
|---|---|---|
| **SMART** (`smart_r.py::SMART`) | $\rho_m = c_m / t_m$ | Running ratio of total reward to total time across all on-policy transitions. |
| **Relaxed SMART** (`smart_r.py::RelaxedSMART`, after Gosavi 2004) | $\rho_m = \text{EMA}(r) / \text{EMA}(\tau)$ | Two independent EMAs (one over rewards, one over sojourn times) with the same rate $\beta$; final $\rho$ is their ratio. Decouples the averaging of rewards from the averaging of durations. |
| **Harmonic / WeightedHarmonic** (`harmonic_r.py`) | $\rho_m$ = weighted harmonic mean of per-transition rates $r/\tau$ | For each transition, forms $\tau/r$, averages it via EMA, and inverts. `WeightedHarmonic` uses $r$ as the weight; `Harmonic` uses uniform weight. Separately handles positive, negative, and zero rewards. |

The repo-owner's note from prior discussion: *SMART computes Σr/Στ, which in
the ergodic limit is an estimator of one of these two quantities (time
rate vs ratio rate — see §1 of this doc and Erel's paper for the precise
labelling); Relaxed SMART's EMA(r)/EMA(τ) targets the other; the harmonic
mean weights every transition equally regardless of duration, so it is
structurally distinct from both and its fixed point is not obviously
either rate in general.*

Under **non-stationarity** (e.g., when failures/repairs create long
sojourns with negative rewards in the Das env) these three estimators
disagree, and the learned policies can differ — that is the empirical
finding the comparison is designed to demonstrate.

### 7.2 Experimental protocol

**Everything identical across the three agents except the rho estimator.**

- Same environment instance parameters (all 9 single-product rows of Table
  1; all 10 multi-product rows of Table 3).
- Same seeds. Use a shared seed list `SEEDS = list(range(40))` to match
  the paper's 40-run averaging.
- Same number of decision epochs and same horizon per episode.
- Same DCM schedules for learning rate and exploration rate.
- Same Q-table initial values (zero in SMDP_Agents' `MAX_REWARDS = 0`).
- Same state representation and (for multi-product) same network
  architecture and encoding.
- For the Relaxed SMART and Harmonic agents, use the default
  `rho_learning_rate = 0.1` unless otherwise justified.

### 7.3 Quantities to save per run

Every training run should save to disk:

1. **Convergence trace**: `(decision_epoch, simulation_time, rho, running_rate = c/t)` at regular intervals (e.g., every 10k epochs).
2. **Learned policy** at end of training: the full greedy action for every
   state encountered (tabular) or a snapshot of the network weights
   (deep).
3. **Greedy-eval average reward rate**: re-run the learned policy with
   exploration disabled on a fresh seed for, say, 500k decision epochs,
   and report the resulting $c_m / t_m$. This is the headline number.
4. **Per-transition log** (at least for a subset of runs, for the journal
   paper's diagnostics): `(state, action, reward, next_state, sojourn,
   rho_before, rho_after)`. Allows offline reconstruction of what the
   three estimators are actually doing per transition.

### 7.4 Plots the journal paper will want

- **Per-system bar chart**: greedy-eval avg reward rate for SMART / Relaxed
  SMART / Harmonic, with 3·std error bars, for each of the 19 systems (9 +
  10). Hypothesis: all three land close on low-non-stationarity systems;
  Harmonic is meaningfully different on high-non-stationarity ones.
- **Rho trajectory overlays**: for a representative system, the three
  $\rho_m$ traces on the same axes across training. Hypothesis: SMART's
  is smoothest (cumulative), Relaxed SMART's responds faster to regime
  shifts, Harmonic's differs under heavy-tailed sojourns.
- **Policy disagreement heat-map** (single-product only, tabular): for
  each (inv, N) cell, does Harmonic recommend the same action as SMART?
  Highlights where the choice of estimator changes the policy itself.

### 7.5 Suggested file layout for the comparison

```
experiments/comparison/
  ├── configs.py                  the 9 + 10 problem instances, shared seeds
  ├── run_all.py                  orchestrates every (system × agent × seed) combo
  ├── agents_factory.py           one place to construct SMART / Relaxed / Harmonic
  ├── save_traces.py              dumps the traces from §7.3
  └── plots/
      ├── plot_bar_chart.py
      ├── plot_rho_traces.py
      └── plot_policy_heatmap.py
```

The `agents_factory.py` ensures the three agents are parameterized
**identically** except for the $\rho$ estimator. This is the single most
important thing to get right for the comparison to be defensible.

---

## 8. Known caveats and open questions

1. **"Repair resets production count" is my assumption**, not explicit in
   the paper. The paper states maintenance resets age and is silent on
   repair. My interpretation was driven by the policy form
   ("maintain if N ≥ Nᵢ") requiring a well-defined N that resets on
   *something*. Sanity-check with Erel if this affects downstream results.
2. The 0.002 gap on System 1 (§4) has not been fully diagnosed. Close
   this before scaling up to all 9 systems.
3. `smdpfier`'s integer-tick duration model is philosophically mismatched
   with this continuous-time problem; the workaround is fine but carries
   a small amount of accidental complexity. If the `smdpfier` dependency
   becomes cumbersome, dropping it is a 20-line change (replace
   `wrap_with_smdpfier` with a direct agent-env loop). The agent loop in
   `train.py` already uses only the standard Gym 5-tuple `step()` API.
4. For Relaxed SMART, the `rho_learning_rate` is not DCM-decayed by
   default. Check whether the paper's and Erel's workshop paper decay
   this quantity or hold it fixed — it matters for convergence analysis.
5. The paper uses CSIM as its discrete-event simulator. Mine is a
   hand-rolled `heapq` calendar. If subtle DES semantics diverge, this is
   the place to look.

---

## 9. How to run things

```bash
# 1. Prep
git clone <this-repo> reproduce-das1999
git clone https://github.com/erelon/SMDP_Agents.git
cd reproduce-das1999
pip install -r requirements.txt

# 2. Verify the env (should print System 1 rate around 0.034 at N>=5)
python experiments/smoke_test_env.py

# 3. Train SMART on System 1 for 3 seeds (~ a few minutes CPU)
python experiments/smart_single_product_smoke.py
```

If either of those two commands changes output meaningfully, the next
agent should stop and diagnose before moving on.

---

*End of handoff. When picking this up, start by reading §3 (locked-in
design), then §4 (what's verified vs not), then §6 (what to do next).
§7 is the plan for the Harmonic / Relaxed SMART extension — run it only
after the Das reproduction is solid.*
