# Reproducing Das et al. (1999) + Extending to Relaxed SMART and Harmonic — Handoff

**To the next agent**: this file and the Das et al. 1999 paper are your
context. Everything you need to continue is here: what was built, what
design decisions are locked, and what remains.

This work supports a journal submission on Harmonic R-Learning for SMDPs
(extension of a workshop paper by the repo owner, Erel). The Das et al.
1999 benchmark is the canonical average-reward SMDP testbed.

> **Latest status (2026-04-29)**: All code is implemented and smoke-tested.
> **What remains is runtime + parallelisation**: running paper-protocol
> sweeps, interpreting `sweep_si_gap` output, and full comparison runs.
> All experiment loops currently run seeds **sequentially** — parallelising
> across seeds is the next code task. GPU is available for torch/DeepQWrapper.

---

## 1. The paper in one paragraph

Das, Gosavi, Mahadevan, Marchalleck (1999), *Solving Semi-Markov Decision
Problems Using Average Reward Reinforcement Learning*, Management Science
45(4), 560–574, introduces **SMART** — a model-free, average-reward
Q-learning variant for SMDPs. The update rule is:

$$R_{\text{new}}(i,a) \leftarrow (1-\alpha_m) R_{\text{old}}(i,a) + \alpha_m \left\{ r_{\text{imm}}(i,j,a) - g_m \tau(i,j,a) + \max_b R_{\text{old}}(j,b) \right\}$$

where $g_m = c_m / t_m$ (cumulative reward / cumulative time, eq. 8).
They benchmark on a preventive-maintenance production-inventory problem:
single-product (Section 4.1, Tables 1–2, exact optimal available) and
five-product (Section 4.2, Tables 3–5, compared against COR and AR
heuristics).

**Key for the journal extension**: SMART estimates ρ as a ratio rate
Σr / Στ. Relaxed SMART uses EMA(r)/EMA(τ). Harmonic uses a weighted
harmonic mean of per-transition rates. These diverge under
non-stationarity, which the Das env naturally exhibits.

---

## 2. Repo layout

```
reproduce_das1999/
├── HANDOFF.md                 this file
├── README.md                  short orientation
├── requirements.txt
├── das_smart/
│   ├── __init__.py
│   ├── envs/
│   │   ├── single_product.py  ✅ continuous-time DES, Section 4.1
│   │   └── multi_product.py   ✅ continuous-time DES, Section 4.2
│   ├── encoding.py            ✅ 41-dim thermometer encoding (Section 4.2.2)
│   ├── configs/
│   │   ├── single_product_table1.py  ✅ 9 systems + Table 2 reference values
│   │   └── multi_product_table3.py   ✅ 10 systems + Table 4 products + Table 5 reference
│   ├── heuristics/
│   │   ├── cor.py             ✅ COR heuristic (Gertsbakh 1976) — analytic T*
│   │   ├── ar.py              ✅ AR heuristic (renewal-reward) — analytic T*
│   │   └── policy.py          ✅ ThresholdPolicy + evaluate_threshold_policy
│   ├── multi_product_training.py  ✅ wires multi_product + DeepQWrapper + thermometer
│   ├── wrapper.py             ✅ smdpfier helper — single-primitive Options
│   └── train.py               ✅ SMART training loop, DCM schedule, greedy eval
├── experiments/
│   ├── smoke_test_env.py              single-product env baseline sweep
│   ├── smart_single_product_smoke.py  SMART learning demo (3 seeds)
│   ├── reproduce_table2.py            9 single-product systems × N seeds
│   ├── reproduce_table5.py            10 multi-product systems × COR/AR/SMART
│   ├── sweep_si_gap.py                ✅ s_i / renewal_on_repair gap analysis
│   ├── plot_figure4.py                ✅ SMART learning curve + AR/COR baselines
│   ├── plot_figure5.py                ✅ sensitivity to maintenance cost
│   ├── taguchi_l8.py                  ✅ L8 fractional-factorial analysis
│   └── comparison/                    SMART vs Relaxed vs Harmonic comparison
│       ├── configs.py                 shared seeds / horizons / DCM params
│       ├── agents_factory.py          identical-protocol builders for 4 estimators
│       ├── save_traces.py             per-run JSON record IO
│       ├── run_all.py                 orchestrator (--smoke / --paper / fine-grained)
│       └── plots/
│           ├── plot_bar_chart.py
│           ├── plot_rho_traces.py
│           └── plot_policy_heatmap.py
├── SMDP_Agents/               ✅ bundled inside repo (not a sibling)
│   └── agents/                SMART, RelaxedSMART, Harmonic, DeepQWrapper, etc.
├── results/
│   ├── table5_*.csv/.md       multi-product COR/AR/SMART results
│   └── comparison/            smoke-test JSON records + plots
└── table2/
    └── table2_*.csv/.md       single-product reproduction (7/9 within band)
```

---

## 3. Design decisions (locked in — do not change without strong reason)

### 3.1 Mapping Das 1999 onto smdpfier

The underlying Gym env handles the entire discrete-event simulation between
decision epochs inside a single `env.step(a)`. It returns the real
continuous-time sojourn in `info["sojourn_time"]`. Each SMDP action is a
single-primitive Option (`Option([a], ...)`). The training loop passes the
real sojourn — not smdpfier's integer `k_exec` — to `agent.learn(...)`.
See `das_smart/wrapper.py` and `das_smart/train.py`.

### 3.2 Single-product env (`das_smart/envs/single_product.py`)

| Decision | Choice | Rationale |
|---|---|---|
| State | `(inventory, production_count_since_last_renewal)` | Matches paper's policy form |
| Renewal events | Both maintenance and repair reset production count | Paper's threshold policy requires this |
| Actions | `0 = continue`, `1 = maintain` | Decision only at part-production completion |
| Vacation | Frozen time-to-failure clock | Paper: "does not age or fail" |
| TTF accumulation | Decremented by each part's production time | Standard DES |
| State caps | `inv_cap = S`, `prod_count_cap = 40` (200 for systems 2, 8) | See configs |

### 3.3 Multi-product env (`das_smart/envs/multi_product.py`)

- 5 products, each with own demand/production/buffer parameters (Table 4).
- Service policy: produce product i until buffer hits S_i; then switch to
  lowest-index product with buffer ≤ s_i; if none, vacation.
- Decision epochs at: production completion, repair completion, maintenance
  completion. Failures go straight to repair (no agent choice).
- AR renewal convention: both repair and maintenance reset age.
- `s_i = S_i - 1` by default (paper is silent on s_i values).

### 3.4 Training loop (`das_smart/train.py`)

- Uses `info["sojourn_time"]` (real continuous time), not smdpfier's `k_exec`.
- DCM search-then-converge schedule: `θ_m = θ₀ / (1 + m²/(θ_τ + m))`.
- `evaluate_policy()` runs greedy (zero exploration) on a fresh seed.

### 3.5 DCM parameters

- Single-product: `θ₀ = 0.1, θ_τ = 50,000` (tuned; paper is silent).
- Multi-product: `θ₀ = 0.1, θ_τ = 10¹¹` (paper Section 4.2.2).

### 3.6 Thermometer encoding (`das_smart/encoding.py`)

41 inputs: 5 buffers × 4 units + 21 age units. Status and current product
are intentionally excluded (matching Section 4.2.2 description).

---

## 4. Verification status

### 4.a Single-product (Table 2)

**Env is correct**: fixed threshold N≥5 on System 1 yields 0.0343 ± 0.0006,
matching the paper's exact optimum of 0.034.

**SMART training** (5 seeds × 200k epochs, 50k eval): 7/9 systems within
the paper's 3σ band. Systems 1 and 3 fall short by ~0.002. See
`table2/table2_20260421_154202.md`.

The paper used 40 seeds × 1M time units. A paper-protocol run has **not**
been attempted and is expected to close the gap.

### 4.b Multi-product (Table 5)

**COR and AR heuristics run** but are systematically shifted 0.1–1.1 below
the paper's values. The `sweep_si_gap.py` script is ready to identify the
best `(s_i, renewal_on_repair)` combination; it has not been run yet.

Key levers for closing the gap:
- `MultiProductParams.renewal_on_repair` flag (default `True`): set to
  `False` for COR's minimal-repair convention.
- `build_params(system_id, s_i=..., renewal_on_repair=...)` accepts overrides.
- `experiments/sweep_si_gap.py` sweeps all s_i strategies × both renewal modes.

### 4.c Comparison harness

`experiments/comparison/run_all.py --smoke` works end-to-end (3 systems ×
3 agents × 3 seeds, 50k epochs). Produces JSON records, bar charts, and
ρ-trace plots. At this low budget, SMART/Relaxed/Harmonic are statistically
indistinguishable (~0.027–0.033 on System 1 vs optimum 0.034).

---

## 5. What remains — TODO (priority order)

### TODO-0: Parallelise seed loops

**All experiment scripts run seeds sequentially.** This is the bottleneck
for paper-protocol runs (40 seeds × 1M epochs = hours serial). The fix is
to use `concurrent.futures.ProcessPoolExecutor` (or `joblib`) to fan out
across seeds, since each seed is fully independent (separate env, separate
agent, separate RNG).

Files that need parallelisation:
- `experiments/reproduce_table2.py` — inner loop at line 259: `for seed in range(args.n_seeds)`
- `experiments/reproduce_table5.py` — `train_smart()` inner loop at line 112: `for seed in range(n_seeds)`
- `experiments/comparison/run_all.py` — `run_sweep()` inner loop at line 215: `for sd in seeds`
- `experiments/sweep_si_gap.py` — two `evaluate_threshold_policy` calls per combo (these already loop seeds internally in `policy.py` line 65)
- `experiments/taguchi_l8.py` — 8 L8 rows, each independent

**Pattern**: replace the inner `for seed` loop with:
```python
from concurrent.futures import ProcessPoolExecutor, as_completed
with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
    futures = {pool.submit(run_one, sid, seed, ...): seed for seed in range(n_seeds)}
    for f in as_completed(futures):
        rec = f.result()
        records.append(rec)
        print(...)
```

For torch/DeepQWrapper (multi-product), each process gets its own model —
no shared GPU state. **GPU is available** on this machine; ensure
`torch.cuda.is_available()` and move models to GPU in
`multi_product_training.py::build_default_network` and the DeepQWrapper
forward pass.

### TODO-1: Run paper-protocol for single-product

```bash
python experiments/reproduce_table2.py --paper
```

If Systems 1 and 3 are still outside the paper's 3σ band, try `θ_τ = 100,000`.

### TODO-2: Run sweep and close COR/AR gap

```bash
python experiments/sweep_si_gap.py --systems 1 2 3 4 5 --n-seeds 5
```

Pick the (s_i, renewal_mode) with smallest |Δ| vs Table 5. Update
`reproduce_table5.py` to use that config for COR/AR evaluation.

### TODO-3: Verify Table 5 SMART column

```bash
python experiments/reproduce_table5.py
```

The SMART column should show finite numbers (zero-sojourn guards are in
`smart_r.py`). If still NaN, check whether `reproduce_table5.py` actually
calls `train_multi_product` — it does (line 114), but verify the
DeepQWrapper is receiving 41-dim float32 tensors.

### TODO-4: Paper-protocol comparison runs

```bash
python experiments/comparison/run_all.py --paper --problems single
python experiments/comparison/run_all.py --paper --problems multi
```

Then generate plots:
```bash
python experiments/comparison/plots/plot_bar_chart.py
python experiments/comparison/plots/plot_rho_traces.py
python experiments/comparison/plots/plot_policy_heatmap.py
```

### TODO-5: Run Figures 4 & 5

```bash
python experiments/plot_figure4.py --system 1 --n-train-epochs 500000
python experiments/plot_figure5.py
```

### TODO-6: Run Taguchi L8

```bash
python experiments/taguchi_l8.py --n-train 500000
```


---

## 6. The comparison plan — SMART vs Relaxed SMART vs Harmonic

### 6.1 The three agents (all in `SMDP_Agents/agents/`)

| Agent | ρ update | Description |
|---|---|---|
| **SMART** | ρ_m = c_m / t_m | Running ratio of total reward to total time |
| **Relaxed SMART** | ρ_m = EMA(r) / EMA(τ) | Two independent EMAs, ratio of their values |
| **Harmonic** | Weighted harmonic mean of r/τ | Averages τ/r via EMA, then inverts |

### 6.2 Experimental protocol

Everything identical across agents except the ρ estimator:
- Same env parameters, seeds (`range(40)`), epochs, horizons.
- Same DCM schedules for learning rate and exploration rate.
- Same Q-table init (zero), same network architecture (multi-product).
- Same thermometer encoding.
- `rho_learning_rate = 0.1` (default) unless justified otherwise.

### 6.3 Quantities saved per run (in `RunRecord`)

1. Convergence traces: `(rho, running_rate)` at log intervals.
2. Greedy-eval average reward rate (headline number).
3. Maintenance counts, wall time, hyperparameters.

### 6.4 Plots for the journal paper

- **Bar chart**: per-system eval rate for 3 agents with 3σ error bars.
- **ρ trajectory overlay**: three ρ_m traces on same axes.
- **Policy disagreement heat-map** (single-product, tabular only).

---

## 7. Open questions and caveats

1. **"Repair resets production count"** is assumed, not explicit in the
   paper. Verify with Erel if needed.
2. **rho_learning_rate for Relaxed SMART**: is it DCM-decayed or held
   fixed? Check Erel's workshop paper.
3. **smdpfier dependency**: philosophically mismatched with continuous-time
   DES. Dropping it is a 20-line change if needed.
4. **DES implementation**: hand-rolled heapq vs the paper's CSIM. Check
   event ordering if subtle divergences appear.

---

## 8. How to run

```bash
cd reproduce_das1999
pip install -r requirements.txt

# Verify env (System 1 rate ~0.034 at N>=5)
python experiments/smoke_test_env.py

# SMART on System 1, 3 seeds (~minutes)
python experiments/smart_single_product_smoke.py

# Table 2 reproduction (9 systems, 5 seeds, ~30 min)
python experiments/reproduce_table2.py

# Table 5 reproduction (COR/AR/SMART on 10 multi-product systems)
python experiments/reproduce_table5.py

# Comparison smoke test (~30 sec)
python experiments/comparison/run_all.py --smoke

# Full comparison (hours/days)
python experiments/comparison/run_all.py --paper
```

---

## 9. Agent routing

**Sonnet** — all TODOs except where noted:

- **TODO-0** (parallelise): mechanical `ProcessPoolExecutor` refactor.
  For GPU multi-product, ensure `torch.cuda.is_available()` is used.
- **TODO-1** through **TODO-6**: execute scripts, check outputs.

**Opus** — escalate if:

- **TODO-2**: sweep shows all Δ_COR and Δ_AR > 0.5 across every
  (s_i, renewal_on_repair) combination → deeper DES semantics mismatch.
- **TODO-3**: SMART column still NaN after confirming `smart_r.py` guards
  are in place and after the minimal debug snippet works → DeepQWrapper
  internals issue.
- **TODO-1**: Systems 1 and 3 still outside 3σ band at 1M epochs with
  `θ_τ = 100,000` → structural issue in env or training loop.

**Human (Erel)** — needed for:

- **Verify "repair resets production count" assumption** (§7 caveat 1).
  This is a modelling assumption that could affect downstream results.
- **Confirm rho_learning_rate for Relaxed SMART** (§7 caveat 2): should
  it be DCM-decayed or held fixed? Check your workshop paper.
- **Review plots and numbers** from TODO-4/5/6 before submitting to journal.

**Rule of thumb**: if the agent has spent 2–3 iterations on a single item
without progress, write "escalate to Opus" with a summary and stop.
