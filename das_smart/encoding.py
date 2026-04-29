"""State encodings for the Das et al. 1999 multi-product problem.

The paper uses a 41-unit "thermometer" encoding (Section 4.2.2):

    "Each buffer was encoded using four input units, where three units were
    successively turned on in equally sized steps, and the last one was used
    to handle the 'excess' value. Similarly, the 'age' of the machine
    (actual simulation time since last renewal) was encoded using 21 input
    units. Here, the age was discretized in steps of 30, with the last unit
    being turned on proportional to the excess value beyond 600."

5 buffers × 4 units = 20  +  21 age units  =  41 input units. The paper
mentions only buffers and age in the encoding; the machine status and the
currently-set-up product type are absent from the description. Most
faithful re-readings of Section 4.2.2 leave them out, so this module
mirrors that. (If you want to add them, encode the status as 4 one-hot bits
and the product type as 5 one-hot bits and concatenate — the agent would
then see a 50-dim vector.)

Reference test vectors are documented in the docstring of
:func:`thermometer_encode_state` for sanity checking.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


# Defaults match the paper. Different envs can pass overrides.
DEFAULT_S_I: Tuple[int, ...] = (30, 20, 15, 15, 10)
AGE_BUCKET_SIZE: float = 30.0
AGE_N_BUCKETS: int = 21
AGE_OVERFLOW_THRESHOLD: float = 600.0   # 20 buckets × 30


# ---------------------------------------------------------------------------
# Buffer encoding (4 units per buffer)
# ---------------------------------------------------------------------------

def thermometer_encode_buffer(level: int, S: int) -> np.ndarray:
    """Encode a single buffer level into 4 input units.

    Three "stair" units fire in equally sized steps from 0 to S; the fourth
    handles overflow. Concretely, the step width is ``S / 3``, and unit k
    (k = 0, 1, 2) fires when ``level >= (k+1) * S / 3``. Unit 3 carries the
    fractional overflow once ``level >= S``.

    For S = 30, this gives:
        level 0   -> [0, 0, 0, 0]
        level 5   -> [0.5, 0, 0, 0]              (5 / 10 of first step)
        level 10  -> [1, 0, 0, 0]
        level 20  -> [1, 1, 0, 0]
        level 30  -> [1, 1, 1, 0]
        level 35  -> [1, 1, 1, 0.5]              (S overflow)
    """
    S = max(int(S), 1)
    out = np.zeros(4, dtype=np.float32)
    step = S / 3.0
    # Units 0..2: ramp up linearly within their respective sub-steps and
    # saturate at 1 once the level passes that step's upper edge.
    for k in range(3):
        lo = k * step
        hi = (k + 1) * step
        if level >= hi:
            out[k] = 1.0
        elif level <= lo:
            out[k] = 0.0
        else:
            out[k] = (level - lo) / step
    # Unit 3: overflow beyond S, capped at 1 at level = 2 S (an arbitrary
    # but symmetric choice — the paper just says "to handle the excess").
    if level > S:
        excess = (level - S) / step
        out[3] = float(min(1.0, max(0.0, excess)))
    return out


# ---------------------------------------------------------------------------
# Age encoding (21 units)
# ---------------------------------------------------------------------------

def thermometer_encode_age(age: float,
                           bucket_size: float = AGE_BUCKET_SIZE,
                           n_buckets: int = AGE_N_BUCKETS) -> np.ndarray:
    """Encode machine age into ``n_buckets`` units (default 21).

    The first ``n_buckets - 1`` units fire one at a time in steps of
    ``bucket_size``; the last unit handles continuous overflow beyond
    ``(n_buckets - 1) * bucket_size``.
    """
    out = np.zeros(n_buckets, dtype=np.float32)
    overflow_threshold = (n_buckets - 1) * bucket_size
    if age <= 0:
        return out
    # Stair units 0..n-2.
    n_full = int(min(n_buckets - 1, age // bucket_size))
    out[:n_full] = 1.0
    # Partial fill in the next stair unit (the one currently being climbed),
    # if we haven't already saturated all stairs.
    if n_full < n_buckets - 1:
        remainder = (age - n_full * bucket_size) / bucket_size
        out[n_full] = float(max(0.0, min(1.0, remainder)))
    # Overflow unit: turned on proportional to excess beyond overflow_threshold.
    if age > overflow_threshold:
        excess = (age - overflow_threshold) / bucket_size
        out[-1] = float(min(1.0, excess))
    return out


# ---------------------------------------------------------------------------
# Full state encoding
# ---------------------------------------------------------------------------

def thermometer_encode_state(
        obs: Sequence,
        S_i: Sequence[int] = DEFAULT_S_I,
        bucket_size: float = AGE_BUCKET_SIZE,
        n_age_buckets: int = AGE_N_BUCKETS,
) -> np.ndarray:
    """Encode a multi-product env observation into a 41-dim float vector.

    The expected ``obs`` layout matches ``MultiProductPMEnv._obs()``:
      ``(b1, b2, b3, b4, b5, age, status, current_product)``.

    Only ``b1..b5`` and ``age`` are used; ``status`` and ``current_product``
    are intentionally ignored, mirroring Section 4.2.2 of the paper.
    """
    n = len(S_i)
    parts = [thermometer_encode_buffer(int(obs[i]), int(S_i[i])) for i in range(n)]
    parts.append(thermometer_encode_age(float(obs[n]),
                                        bucket_size=bucket_size,
                                        n_buckets=n_age_buckets))
    return np.concatenate(parts).astype(np.float32)


def encoded_state_dim(n_products: int = 5,
                      n_age_buckets: int = AGE_N_BUCKETS) -> int:
    """Length of the thermometer feature vector for ``n_products`` buffers."""
    return 4 * n_products + n_age_buckets


__all__ = [
    "thermometer_encode_buffer",
    "thermometer_encode_age",
    "thermometer_encode_state",
    "encoded_state_dim",
    "DEFAULT_S_I",
    "AGE_BUCKET_SIZE",
    "AGE_N_BUCKETS",
    "AGE_OVERFLOW_THRESHOLD",
]
