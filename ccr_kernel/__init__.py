"""Discrete worldline kernel of Causal Capacity Relativity (CCR), thesis section 10.5 and 30.3.

Every function works in the dimensionless step variable
    eps   = a * dtau / (2c)          (uniform proper acceleration a)
    delta = l_P / R                  (de Sitter horizon at R = c/H)
with dtau = 2 l_P / c the interval between writes, and x = omega * dtau.
"""
from .kernel import (  # noqa: F401
    inertial_weight,
    shortfall,
    shortfall_power,
    spectrum,
    bose_einstein,
    desitter_weight_difference,
)
from . import constants, physical  # noqa: F401
