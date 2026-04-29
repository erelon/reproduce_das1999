# Reproducing Das et al. (1999) + Extending to Relaxed SMART and Harmonic — Handoff

**To the next agent**: this file and the Das et al. 1999 paper are your
context. Everything you need to continue is here: what was built, what
design decisions are locked, and what remains.

This work supports a journal submission on Harmonic R-Learning for SMDPs
(extension of a workshop paper by the repo owner, Erel). The Das et al.
1999 benchmark is the canonical average-reward SMDP testbed.

> **Latest status (2026-04-29)**: All code is implemented, parallelised,
> and smoke-tested. Paper-protocol Table 2 run complete: 8/9 systems within
> band (θ_τ=100k). **System 1 remains outside — escalate to Opus.**
> COR/AR sweep ran: all Δ_COR > 0.5 — **escalate to Opus.** SMART Table 5
> column produces finite numbers. Comparison smoke works. TODO-5/6 not yet
> run. GPU is available for torch/DeepQWrapper.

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
    └── table2_*.csv/.md       single-product reproduction (8/9 within band)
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

**Paper-protocol run complete** (40 seeds × 1M epochs):
- θ_τ=10k: 5/9 within band (2, 5, 7, 8, 9).
- θ_τ=100k retry on 1, 3, 4, 6: 3/4 fixed (3, 4, 6 now within band).
- **8/9 systems within band. System 1 still outside** (our +0.0307 vs
  paper 0.033 ± 0.00125). This is a ~0.002 structural gap that does not
  close with more epochs or faster DCM decay.

See `results/table2_paper_run.log` and `results/table2_paper_theta100k.log`.

### 4.b Multi-product (Table 5)

**COR and AR heuristics** systematically shifted 0.1–1.1 below paper values.

**Sweep ran** (`sweep_si_gap.py --systems 1 2 3 4 5 --n-seeds 5`):
- All Δ_COR > 0.75 across every (s_i, renewal_on_repair) combination.
- Best AR config: `s_i=0, AR-renewal` with |Δ_AR| ≈ 0.21–0.31.
- **No parameter combination closes the COR gap** → escalate to Opus.

See `results/sweep_si_gap.log`.

**SMART column now produces finite numbers** (zero-sojourn guards work).
Full-budget Table 5 run not yet attempted.

### 4.c Comparison harness

`experiments/comparison/run_all.py --smoke` works end-to-end (3 systems ×
3 agents × 3 seeds, 50k epochs). Produces JSON records, bar charts, and
ρ-trace plots. At this low budget, SMART/Relaxed/Harmonic are statistically
indistinguishable (~0.027–0.033 on System 1 vs optimum 0.034).

---

## 5. What remains — TODO (priority order)

### TODO-A: ⚠️ OPUS — Fix System 1 single-product gap

System 1 eval rate is +0.0307 vs paper's 0.033 ± 0.00125. The gap persists
at 40 seeds × 1M epochs with θ_τ=100k. This is a structural issue — not a
budget or schedule problem. Likely candidates:
- DES event ordering (production–failure race semantics)
- Vacation-end trigger (when inv drops to s=2, is production immediate?)
- Time-to-failure clock handling across vacation boundaries

### TODO-B: ⚠️ OPUS — Fix COR/AR multi-product gap

All Δ_COR > 0.75 across every (s_i, renewal_on_repair) combination.
Best AR config (s_i=0, AR-renewal) still has |Δ_AR| ≈ 0.21–0.31.
The issue is not s_i or renewal semantics alone. Likely candidates:
- Reward accounting: are demand revenues correctly accumulated between
  decision epochs? The paper may count revenue differently.
- Service policy: our lowest-index dispatch may differ from the paper's
  intended priority rule in edge cases (simultaneous buffer depletions).
- COR formula implementation: verify the analytical T* computation matches
  the paper's exact formulation (particularly the expected-failures term).

### TODO-C: Paper-protocol comparison runs (after A/B resolved)

```bash
python experiments/comparison/run_all.py --paper --problems single
python experiments/comparison/run_all.py --paper --problems multi
```

### TODO-D: Run Figures 4 & 5

```bash
python experiments/plot_figure4.py --system 1 --n-train-epochs 500000
python experiments/plot_figure5.py
```

### TODO-E: Run Taguchi L8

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

**Opus** — required now for:

- **TODO-A**: System 1 single-product structural gap. Needs careful DES
  semantics review against the paper.
- **TODO-B**: COR/AR multi-product gap. No parameter sweep closed it;
  needs deep reasoning about reward accounting, service policy, or the
  analytical heuristic formulas.

**Sonnet** — after Opus resolves A/B:

- **TODO-C**: run `run_all.py --paper`, generate comparison plots.
- **TODO-D**: run `plot_figure4.py` and `plot_figure5.py`.
- **TODO-E**: run `taguchi_l8.py`.

**Human (Erel)** — needed for:

- **Verify "repair resets production count" assumption** (§7 caveat 1).
- **Confirm rho_learning_rate for Relaxed SMART** (§7 caveat 2): DCM-decayed
  or held fixed?
- **Review plots and numbers** from TODO-C/D/E before journal submission.
