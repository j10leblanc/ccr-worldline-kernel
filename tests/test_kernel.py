import math

import numpy as np
import pytest

from ccr_kernel import (
    bose_einstein,
    desitter_weight_difference,
    inertial_weight,
    shortfall,
    shortfall_power,
    spectrum,
)
from ccr_kernel import physical as ph


def test_inertial_weight_is_pi_over_6():  # eq. (10.9)
    assert inertial_weight(2.0) == pytest.approx(math.pi / 6, rel=1e-12)


def test_nearest_write_share_is_one_over_pi():  # K(2 l_P) = 1/pi
    assert 4.0 / (math.pi * 2.0**2) == pytest.approx(1 / math.pi)


@pytest.mark.parametrize("eps", [1e-4, 1e-3, 1e-2, 0.1, 0.3])
def test_shortfall_closed_form(eps):  # eq. (10.10): -eps/pi + eps^2/(6 pi)
    assert shortfall(eps) == pytest.approx(-eps / math.pi + eps**2 / (6 * math.pi), rel=1e-9)


@pytest.mark.parametrize("eps", [1e-3, 1e-2, 0.05, 0.3])
@pytest.mark.parametrize("r", [0.01, 0.1, 0.3, 1.0, 3.0])
def test_spectrum_is_bose_einstein(eps, r):  # eq. (10.12)
    x = r * eps
    lhs, rhs = spectrum(eps, x), bose_einstein(eps, x)
    assert lhs == pytest.approx(rhs, rel=1e-8, abs=1e-14)


def test_spectrum_zero_frequency_limit():
    eps = 0.02
    assert spectrum(eps, 0.0) == pytest.approx(shortfall(eps), rel=1e-12)


def test_spectrum_repeats_with_period_2pi():  # ceiling at omega ~ pi/dtau
    eps = 0.1
    for x in [0.05, 0.4, 1.3]:
        assert spectrum(eps, x + 2 * math.pi) == pytest.approx(spectrum(eps, x), rel=1e-12)


@pytest.mark.parametrize("p,expected", [(1.5, 0.5), (2.0, 1.0), (2.5, 1.5), (4.0, 2.0), (5.0, 2.0)])
def test_power_law_order(p, expected):  # Sec. 10.5: order a^(p-1) for 1<p<3, a^2 beyond
    e1, e2 = 1e-4, 1e-3
    slope = math.log(abs(shortfall_power(e2, p) / shortfall_power(e1, p))) / math.log(e2 / e1)
    assert slope == pytest.approx(expected, abs=0.02)


def test_only_area_kernel_is_linear():
    e1, e2 = 1e-4, 1e-3
    for p in np.arange(1.25, 5.01, 0.25):
        slope = math.log(abs(shortfall_power(e2, p) / shortfall_power(e1, p))) / math.log(10)
        assert (abs(slope - 1.0) < 0.02) == (abs(p - 2.0) < 1e-9)


def test_rate_is_cutoff_independent():  # eq. (10.11): rate -> a/(2 pi c)
    from ccr_kernel.constants import c

    a = 1.0
    target = a / (2 * math.pi * c)
    for eps in [1e-4, 1e-3, 1e-2]:
        assert ph.shed_rate(a, eps) / target == pytest.approx(1 - eps / 6, rel=1e-8)


@pytest.mark.parametrize("delta,N", [(1e-3, 100_000), (1e-2, 20_000)])
def test_desitter_split(delta, N):  # Sec. 30.3
    direct = desitter_weight_difference(delta, N)
    split = shortfall(delta) + N * delta**2 / math.pi
    # the finite-N sum omits (1/pi) sum_{n>N} [delta^2/sinh^2(n delta) - 1/n^2];
    # for N delta >> 1 the sinh term is ~exp(-2 N delta), so only the 1/n^2 tail remains
    from ccr_kernel.kernel import _zeta_tail

    assert direct == pytest.approx(split + _zeta_tail(2.0, N) / math.pi, abs=1e-13)


def test_rho_lambda_identity():  # Sec. 30.3: sigma_LB E_res H/c = 3 H^2 c^2/(8 pi G)
    for h in [40.0, 55.8, 70.0]:
        H = ph.km_s_Mpc(h)
        assert ph.rho_lambda(H) == pytest.approx(ph.critical_density(H), rel=1e-12)
