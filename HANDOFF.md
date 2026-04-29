# Reproducing Das et al. (1999) + Extending to Relaxed SMART and Harmonic — Handoff

**To the next agent**: this file and the Das et al. 1999 paper are your
context. Everything you need to continue is here: what was built, what
design decisions are locked, and what remains.

This work supports a journal submission on Harmonic R-Learning for SMDPs
(extension of a workshop paper by the repo owner, Erel). The Das et al.
1999 benchmark is the canonical average-reward SMDP testbed.

> **Latest status (2026-04-29)**: Single-product comparison complete (1,080
> runs, plots generated). Multi-product comparison **running in background**
> (check `results/comparison_paper_multi.log`). Figures 4/5 and Taguchi L8
> complete. **GPU fix applied** — `DeepQWrapper` now auto-detects and uses
> CUDA; multi-product run needs to be restarted to benefit from it.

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

**Paper-protocol run** (40 seeds × 1M epochs): 8/9 systems within band
(θ_τ=100k). System 1 was outside due to a bug in SMART's ρ update — the
`with_rho_trick=True` flag skipped `calc_new_rho` on off-policy steps,
but the paper's eq. 8 accumulates c_m and t_m over ALL decision epochs.
Fix: overrode `update_table` in SMART to always call `calc_new_rho`.
After fix, System 1 eval mean = +0.0321 (5 seeds × 200k; within range).

### 4.b Multi-product (Table 5)

**COR/AR gap partially resolved.** Two fixes applied:

1. **Minimal repair**: `renewal_on_repair=False` now uses conditional TTF
   sampling (`_sample_conditional_ttf(age)`) instead of a fresh TTF draw.
2. **Renewal conventions**: COR evaluated with `renewal_on_repair=False`;
   AR evaluated with `renewal_on_repair=True`.

Remaining gap: COR ~1.0–1.7 below paper, AR ~0.15–0.33 below. All Table
3/4 parameters verified against the PDF. The discrepancy likely stems from
the paper's CSIM simulator model and cannot be resolved without original
source code. The comparison harness is unaffected since all agents use the
same env.

**SMART column produces finite numbers** (zero-sojourn guards work).

### 4.c Comparison harness

**Single-product complete** (40 seeds × 1M epochs, 9 systems × 3 agents = 1,080 runs):
- JSON records in `results/comparison/single_sys*.json`
- `results/comparison/bar_chart.png` — eval rates for SMART/RelaxedSMART/Harmonic
- `results/comparison/rho_traces.png` — ρ trajectory overlays
- `results/comparison/policy_heatmap.png` — tabular policy disagreement

**Multi-product running** (5M epochs/run, 10 systems × 3 agents × 40 seeds = 1,200 runs).
Check `results/comparison_paper_multi.log` for progress.

---

## 5. What remains — TODO (priority order)

### TODO-C (restart): Re-run multi-product comparison with GPU

The background multi-product run was on CPU (GPU fix applied after it started).
Kill it and restart:

```bash
python experiments/comparison/run_all.py --paper --problems multi
```

Then re-generate plots once complete:
```bash
python experiments/comparison/plots/plot_bar_chart.py
python experiments/comparison/plots/plot_rho_traces.py
```

### TODO-D: Rerun Figure 4 with full budget

SMART at 500k epochs is underfitted (eval = −9.54). Rerun with 5M epochs
to match the paper's learning curve:

```bash
python experiments/plot_figure4.py --system 1 --n-train-epochs 5000000
```

### ✅ Complete

- Single-product comparison: 1,080 runs, all plots (`bar_chart.png`,
  `rho_traces.png`, `policy_heatmap.png`) in `results/comparison/`
- Figure 5: `results/figure5.png`
- Figure 4 (partial, 500k epochs): `results/figure4.png`
- Taguchi L8: `results/taguchi_l8_20260429_123523.csv`
  — Cr (repair cost) dominates with 100% of SS (consistent with Das Table 7)
  — Grand mean = −9.06, Cr effect Δ = −10.79
- GPU fix: `DeepQWrapper` now auto-detects CUDA and moves network + tensors
  to GPU (validated: 17 MB allocated on `cuda:0` per learn step)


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

**No agent action needed right now** — multi-product run is in progress.

Once `comparison_paper_multi.log` shows completion (1,200 records):

**Sonnet**:
- Kill the CPU-bound multi-product run and restart it (TODO-C).
- Rerun Figure 4 with `--n-train-epochs 5000000` (TODO-D).

**Human (Erel)** — review and decisions needed:
- **Single-product comparison plots** (`bar_chart.png`, `rho_traces.png`,
  `policy_heatmap.png`) — do SMART/RelaxedSMART/Harmonic differ meaningfully?
- **Taguchi L8 result** — Cr dominates with 100% SS; consistent with paper?
- **Accept remaining COR gap** (~1.0 below paper values) as CSIM artifact,
  or investigate further before submission.
- **Verify "repair resets production count"** assumption (§7 caveat 1).
- **Confirm rho_learning_rate for Relaxed SMART** (§7 caveat 2): DCM-decayed
  or held fixed?
