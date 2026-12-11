"""Physical readings of the kernel: Unruh and de Sitter temperatures, E_res, rho_Lambda."""
from __future__ import annotations

import math

from .constants import G, Mpc, c, hbar, k_B, l_P

DTAU = 2.0 * l_P / c  # interval between writes, s


def shed_rate(a: float, eps: float | None = None) -> float:
    """Rate (s^-1) at which weight is shed: |shortfall(eps)| / dtau.

    eps defaults to the physical a dtau / 2c. Passing a larger eps shows the lattice
    correction; the leading term a/(2 pi c) does not depend on dtau.
    """
    from .kernel import shortfall

    if eps is None:
        eps = a * DTAU / (2.0 * c)
        return eps / math.pi / DTAU * (1.0 - eps / 6.0)  # closed form; eps ~ 1e-50
    dtau = 2.0 * c * eps / a
    return -shortfall(eps) / dtau


def unruh_temperature(a: float) -> float:
    """Eq. (10.11): k_B T_U = hbar a / (2 pi c)."""
    return hbar * a / (2.0 * math.pi * c * k_B)


def desitter_temperature(H: float) -> float:
    """Eq. (30.4): k_B T_dS = hbar H / (2 pi)."""
    return hbar * H / (2.0 * math.pi * k_B)


def generation_cost(H: float) -> float:
    """Eq. (30.5): E_res = 6 * (1/2) k_B T_dS = 3 hbar H / (2 pi)."""
    return 3.0 * hbar * H / (2.0 * math.pi)


def rho_lambda(H: float) -> float:
    """Eq. (30.2) with sigma_LB = 1/(4 l_P^2): sigma_LB * E_res * H / c."""
    return generation_cost(H) * H / c / (4.0 * l_P**2)


def critical_density(H: float) -> float:
    """3 H^2 c^2 / (8 pi G), energy density."""
    return 3.0 * H**2 * c**2 / (8.0 * math.pi * G)


def km_s_Mpc(h: float) -> float:
    return h * 1e3 / Mpc
