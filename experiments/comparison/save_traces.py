"""IO helpers for the SMART/Relaxed/Harmonic comparison runs.

Each run produces a structured JSON record that downstream plotting can
consume without re-running training. Convergence traces (rho, running
rate) are saved alongside the headline greedy-eval rate.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import List, Optional


@dataclass
class RunRecord:
    """One (problem_kind, system_id, agent_name, seed) training run."""
    problem_kind: str               # "single" or "multi"
    system_id: int
    agent_name: str                 # "SMART" / "RelaxedSMART" / "Harmonic" / ...
    seed: int

    # Training summary
    train_rate: float               # Σr / Στ over training (running rate)
    eval_rate: float                # greedy-policy avg-reward rate

    # Final rho estimate seen by the agent.
    rho_final: float

    # Counters
    n_decision_epochs_train: int
    n_decision_epochs_eval: int
    n_maintenances_train: int
    n_maintenances_eval: int

    wall_seconds: float

    # Convergence traces (sampled at log_every).
    rho_trace: List[float] = field(default_factory=list)
    rate_trace: List[float] = field(default_factory=list)

    # Optional: hyperparameter snapshot for reproducibility.
    learning_rate: float = 0.1
    exploration_rate: float = 0.1
    rho_learning_rate: float = 0.1
    theta_tau_lr: float = 0.0
    theta_tau_eps: float = 0.0


def save_run(record: RunRecord, output_dir: str) -> str:
    """Persist one ``RunRecord`` to ``<output_dir>/<key>.json`` and return path."""
    os.makedirs(output_dir, exist_ok=True)
    key = (
        f"{record.problem_kind}_sys{record.system_id:02d}"
        f"_{record.agent_name}_seed{record.seed:02d}"
    )
    path = os.path.join(output_dir, key + ".json")
    with open(path, "w") as f:
        json.dump(asdict(record), f, indent=2)
    return path


def load_run(path: str) -> RunRecord:
    with open(path) as f:
        data = json.load(f)
    return RunRecord(**data)


def load_all_runs(output_dir: str) -> List[RunRecord]:
    """Load every ``RunRecord`` JSON file from ``output_dir``."""
    if not os.path.isdir(output_dir):
        return []
    out: List[RunRecord] = []
    for name in sorted(os.listdir(output_dir)):
        if name.endswith(".json"):
            try:
                out.append(load_run(os.path.join(output_dir, name)))
            except Exception as exc:  # noqa: BLE001
                # Skip malformed records.
                print(f"[warn] could not load {name}: {exc}")
    return out
