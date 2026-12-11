"""The worldline kernel K(s) = 4 l_P^2 / (pi s^2) summed over a knot's own earlier writes.

Sums are evaluated directly over n with the slowly decaying 1/n^p pieces handled in
closed form, so the cancellation between the accelerated and inertial sums is exact to
double precision. Nothing here is fitted.
"""
from __future__ import annotations

import math

import numpy as np

_CUT = 60.0  # terms beyond n*eps = 60 contribute below exp(-120); dropped


def _n(eps: float) -> np.ndarray:
    return np.arange(1, int(math.ceil(_CUT / eps)) + 1, dtype=float)


def _zeta_tail(p: float, N: int) -> float:
    """sum_{n>N} n^-p by Euler-Maclaurin (error O(N^{-p-3}))."""
    return N ** (1 - p) / (p - 1) - 0.5 * N ** (-p) + p / 12.0 * N ** (-p - 1)


def _zeta(p: float, N: int = 10_000) -> float:
    n = np.arange(1, N + 1, dtype=float)
    return float(np.sum(n ** (-p))) + _zeta_tail(p, N)


def inertial_weight(p: float = 2.0) -> float:
    """Weight on a straight worldline, (1/pi) sum_n (2 l_P / s_n)^p with s_n = 2 n l_P.

    For the thesis kernel (p = 2) this is (1/pi)(pi^2/6) = pi/6, eq. (10.9).
    """
    if p <= 1:
        return math.inf
    return _zeta(p) / math.pi


def shortfall(eps: float) -> float:
    """Eq. (10.10): (1/pi) sum_n [eps^2/sinh^2(n eps) - 1/n^2].

    Under constant proper acceleration the n-th earlier write sits at
    s_n = 2 l_P sinh(n eps)/eps, so K(s_n) = eps^2 / (pi sinh^2(n eps)).
    Returns the (negative) change in weight per write.
    """
    n = _n(eps)
    a = float(np.sum((eps / np.sinh(n * eps)) ** 2))
    return (a - math.pi**2 / 6.0) / math.pi


def shortfall_power(eps: float, p: float) -> float:
    """Same shortfall for a trial kernel K_p(s) = (1/pi)(2 l_P/s)^p, p > 1."""
    n = _n(eps)
    N = int(n[-1])
    acc = float(np.sum((eps / np.sinh(n * eps)) ** p))
    inert = float(np.sum(n ** (-p))) + _zeta_tail(p, N)
    return (acc - inert) / math.pi


def _cos_over_n2(x: float) -> float:
    """sum_n cos(n x)/n^2 = pi^2/6 - pi x/2 + x^2/4 on 0 <= x <= 2 pi."""
    x = math.fmod(abs(x), 2 * math.pi)
    return math.pi**2 / 6.0 - math.pi * x / 2.0 + x * x / 4.0


def spectrum(eps: float, x: float) -> float:
    """Eq. (10.12) left side: shortfall resolved by x = omega * dtau.

    (1/pi) sum_n [eps^2/sinh^2(n eps) - 1/n^2] cos(n x)
    """
    n = _n(eps)
    a = float(np.sum((eps / np.sinh(n * eps)) ** 2 * np.cos(n * x)))
    return (a - _cos_over_n2(x)) / math.pi


def bose_einstein(eps: float, x: float) -> float:
    """Eq. (10.12) right side: -x/(exp(hbar omega / k T_U) - 1) + eps^2/(6 pi).

    hbar omega / (k_B T_U) = 2 pi c omega / a = pi x / eps.
    """
    return -x / math.expm1(math.pi * x / eps) + eps**2 / (6.0 * math.pi)


def desitter_weight_difference(delta: float, N: int) -> float:
    """Direct sum of eq. (30.3) minus the inertial weight over N earlier writes.

    (1/pi) sum_{n=1}^{N} [delta^2/tanh^2(n delta) - 1/n^2]
    The thesis splits this as  shortfall(delta) + N delta^2/pi  (Sec. 30.3).
    """
    n = np.arange(1, N + 1, dtype=float)
    return float(np.sum(delta**2 / np.tanh(n * delta) ** 2 - n ** (-2.0))) / math.pi
