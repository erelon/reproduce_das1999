"""Shared problem instances and seeds for the SMART/Relaxed/Harmonic
comparison.

Per HANDOFF.md §7.2: same env params, same seeds, same training horizon,
same DCM schedules, same network architecture across the three agents.
This module names those shared values once so every experiment can pick
them up.
"""
from __future__ import annotations

from typing import List, Tuple

from das_smart.configs.multi_product_table3 import (
    TABLE3_SYSTEMS,
    list_system_ids as list_multi_ids,
)
from das_smart.configs.single_product_table1 import (
    TABLE1_SYSTEMS,
    list_system_ids as list_single_ids,
)


# 40 seeds matching Das et al. 1999's averaging protocol.
SEEDS: Tuple[int, ...] = tuple(range(40))


# All 9 single-product systems (Table 1) and 10 multi-product systems
# (Table 3) — 19 problem instances in total.
SINGLE_PRODUCT_SYSTEM_IDS: Tuple[int, ...] = tuple(list_single_ids())
MULTI_PRODUCT_SYSTEM_IDS: Tuple[int, ...] = tuple(list_multi_ids())


# Default training protocol — match the paper's "1 million decision epochs"
# and "5 million decision epochs" budgets respectively.
SINGLE_PRODUCT_N_TRAIN_EPOCHS: int = 1_000_000
MULTI_PRODUCT_N_TRAIN_EPOCHS: int = 5_000_000

SINGLE_PRODUCT_N_EVAL_EPOCHS: int = 200_000
MULTI_PRODUCT_N_EVAL_EPOCHS: int = 1_000_000

SINGLE_PRODUCT_HORIZON: float = 1_000_000.0    # 1M time units
MULTI_PRODUCT_HORIZON: float = 5_000_000.0     # 5M time units


# DCM schedule parameters. The paper uses 10**11 for the multi-product
# problem and is silent for single-product (HANDOFF.md §3.4).
# Increased from 10_000 to 50_000 to help Systems 1 & 3 converge (TODO-1).
SINGLE_PRODUCT_DCM_THETA_TAU: float = 50_000.0
MULTI_PRODUCT_DCM_THETA_TAU: float = 1e11


# Network architecture used for the multi-product problem. The paper used
# "two multilayer feed-forward neural nets" (one per action). We use a
# single net with two outputs — equivalent at this scale and what
# DeepQWrapper expects.
NET_HIDDEN_LAYERS: Tuple[int, ...] = (32, 32)


def fast_smoke_overrides() -> dict:
    """Cheap config for end-to-end pipeline tests (a few minutes total)."""
    return dict(
        SEEDS=tuple(range(3)),
        SINGLE_PRODUCT_N_TRAIN_EPOCHS=20_000,
        MULTI_PRODUCT_N_TRAIN_EPOCHS=20_000,
        SINGLE_PRODUCT_N_EVAL_EPOCHS=10_000,
        MULTI_PRODUCT_N_EVAL_EPOCHS=10_000,
        SINGLE_PRODUCT_HORIZON=200_000.0,
        MULTI_PRODUCT_HORIZON=500_000.0,
    )
