"""Configuration modules for the Das et al. 1999 reproduction.

Each module here parametrises a group of problem instances from the paper
(e.g. the 9 single-product systems of Table 1) in a way that can be
consumed directly by the env constructor and the training scripts.
"""
from .single_product_table1 import (
    TABLE1_SYSTEMS,
    TABLE1_OPTIMAL,
    SingleProductSystem,
    build_params,
    list_system_ids,
)

__all__ = [
    "TABLE1_SYSTEMS",
    "TABLE1_OPTIMAL",
    "SingleProductSystem",
    "build_params",
    "list_system_ids",
]
