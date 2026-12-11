"""Reproduce every number and figure in the README.

    python scripts/run_all.py            # writes figures/*.png and results.md
"""
from __future__ import annotations

import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ccr_kernel import (  # noqa: E402
    bose_einstein,
    desitter_weight_difference,
    inertial_weight,
    shortfall,
    shortfall_power,
    spectrum,
)
from ccr_kernel import physical as ph  # noqa: E402
from ccr_kernel.constants import c, l_P  # noqa: E402
from ccr_kernel.kernel import _zeta_tail  # noqa: E402

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# Reference categorical palette, fixed order (blue, orange, aqua, yellow, magenta)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "legend.frameon": False, "savefig.dpi": 160, "figure.dpi": 100,
})

out: list[str] = []


def row(name, val, ref=""):
    out.append(f"| {name} | {val} | {ref} |")


# ---------------------------------------------------------------- 1. spectrum
# Remove the flat lattice term eps^2/(6 pi) and divide by eps: every eps then falls on
# the single Bose-Einstein curve -r/(exp(pi r) - 1), r = omega*dtau/eps.
fig, (ax, axr) = plt.subplots(2, 1, figsize=(7, 5.6), sharex=True,
                              gridspec_kw={"height_ratios": [3, 1.3]})
r = np.linspace(0.002, 4.0, 400)
ax.plot(r, -r / np.expm1(np.pi * r), color=INK, lw=1.6, label="Bose–Einstein at $T_U$")
maxdev = 0.0
markers = ["o", "s", "D"]
for i, eps in enumerate([0.01, 0.1, 0.3]):
    lhs = np.array([spectrum(eps, x) for x in r * eps])
    rhs = np.array([bose_einstein(eps, x) for x in r * eps])
    thermal = (lhs - eps**2 / (6 * np.pi)) / eps
    sl = slice(i * 8, None, 24)
    ax.plot(r[sl], thermal[sl], markers[i], ms=6, mfc=SERIES[i], mec="white", mew=1.2,
            lw=0, label=f"discrete sum, ε = {eps}")
    dev = np.abs(lhs - rhs) / eps
    maxdev = max(maxdev, dev.max())
    axr.semilogy(r, np.maximum(dev, 1e-18), color=SERIES[i], lw=1.3)
ax.set_ylabel("(shortfall − ε²/6π) ÷ ε")
ax.set_title("Kernel sum resolved by frequency vs Bose–Einstein at $T_U$, eq. (10.12)",
             fontsize=10, loc="left", color=INK)
ax.legend(loc="lower right")
axr.set_ylabel("|difference| ÷ ε")
axr.set_xlabel("ħω / (π k_B T_U)  =  ωΔτ / ε")
axr.set_ylim(1e-18, 1e-11)
fig.tight_layout()
fig.savefig(FIG / "spectrum.png")
plt.close(fig)

# ------------------------------------------------------------ 2. kernel power
fig, ax = plt.subplots(figsize=(7, 4.6))
eps_grid = np.logspace(-4, -1, 13)
ps = [1.5, 2.0, 2.5, 3.0, 4.0]
slopes = {}
for i, p in enumerate(ps):
    y = np.array([abs(shortfall_power(e, p)) for e in eps_grid])
    ax.loglog(eps_grid, y, color=SERIES[i], marker="o", ms=4, lw=1.6 if p != 2 else 2.6)
    slopes[p] = math.log(y[4] / y[0]) / math.log(eps_grid[4] / eps_grid[0])
    lab = f"p = {p:g}  (slope {slopes[p]:.2f})"
    ax.annotate(lab, (eps_grid[0], y[0]), xytext=(-8, 0), textcoords="offset points",
                ha="right", va="center", fontsize=9, color=INK,
                fontweight="bold" if p == 2 else "normal")
ax.set_xlim(eps_grid[0] / 25, eps_grid[-1] * 1.5)
ax.set_xlabel("ε = aΔτ / 2c   (∝ acceleration)")
ax.set_ylabel("|shortfall per write|")
ax.set_title("Kernel 1/sᵖ: only p = 2 (area) gives a shortfall linear in a", fontsize=10,
             loc="left", color=INK)
fig.tight_layout()
fig.savefig(FIG / "kernel_power.png")
plt.close(fig)

# --------------------------------------------------------- 3. cutoff / lattice
fig, ax = plt.subplots(figsize=(7, 3.8))
eg = np.logspace(-5, -0.3, 30)
ratio = np.array([ph.shed_rate(1.0, e) / (1.0 / (2 * math.pi * c)) for e in eg])
ax.semilogx(eg, ratio, color=SERIES[0], marker="o", ms=4, lw=0, label="discrete sum")
ax.semilogx(eg, 1 - eg / 6, color=INK2, lw=1.2, ls="--", label="1 − ε/6")
ax.axhline(1.0, color=INK2, lw=0.8)
ax.set_xlabel("ε = aΔτ / 2c   (lab accelerations: ε < 10⁻³⁰)")
ax.set_ylabel("shed rate ÷ a/(2πc)")
ax.set_title("Shed rate is a/(2πc) independent of Δτ; lattice correction is ε/6",
             fontsize=10, loc="left", color=INK)
ax.legend(loc="lower left")
fig.tight_layout()
fig.savefig(FIG / "cutoff.png")
plt.close(fig)

# ------------------------------------------------------------------ numbers
out += ["## Kernel identities (dimensionless)", "",
        "| check | computed | thesis |", "|---|---|---|"]
row("inertial weight Σ 1/(πn²)", f"{inertial_weight(2.0):.15f}", f"π/6 = {math.pi/6:.15f} (10.9)")
for e in [1e-3, 1e-2, 0.1]:
    row(f"shortfall, ε = {e:g}", f"{shortfall(e):.12e}",
        f"−ε/π + ε²/6π = {-e/math.pi + e*e/(6*math.pi):.12e} (10.10)")
row("max |spectrum − Bose–Einstein| ÷ ε, ε ∈ {0.01,0.1,0.3}", f"{maxdev:.1e}", "0 (10.12)")
for p in ps:
    exp = {1.5: "0.5", 2.0: "1", 2.5: "1.5", 3.0: "2 (log-corrected)", 4.0: "2"}[p]
    row(f"shortfall order in a, p = {p:g}", f"{slopes[p]:.3f}", exp)
for delta, N in [(1e-3, 100_000), (1e-2, 20_000)]:
    d = desitter_weight_difference(delta, N)
    s = shortfall(delta) + N * delta**2 / math.pi + _zeta_tail(2.0, N) / math.pi
    row(f"de Sitter direct sum, δ = {delta:g}, N = {N}", f"{d:.12e}",
        f"shortfall(δ) + Nδ²/π + tail = {s:.12e} (§30.3)")

out += ["", "## Physical readings (SI)", "", "| quantity | value | thesis |", "|---|---|---|"]
for a, lab in [(9.80665, "g"), (1e20, "10²⁰ m s⁻²")]:
    row(f"T_U at a = {lab}", f"{ph.unruh_temperature(a):.4e} K", "ħa/(2πck_B) (10.11)")
row("lattice term ε/6 at a = g", f"{9.80665 * l_P / (6 * c**2):.2e}", "< 10⁻³⁰ for lab a")
H0, OL = 67.4, 0.685
Hinf = ph.km_s_Mpc(H0 * math.sqrt(OL))
row("H∞ = H₀√Ω_Λ", f"{H0*math.sqrt(OL):.2f} km s⁻¹ Mpc⁻¹", "55.8")
row("T_dS", f"{ph.desitter_temperature(Hinf):.3e} K", "≈ 2 × 10⁻³⁰ K (30.4)")
row("E_res = 3ħH∞/2π", f"{ph.generation_cost(Hinf):.3e} J", "≈ 9 × 10⁻⁵³ J (30.5)")
row("ρ_Λ = σ_LB E_res H∞/c", f"{ph.rho_lambda(Hinf):.4e} J m⁻³", "≈ 5.3 × 10⁻¹⁰ J m⁻³")
row("3H∞²c²/(8πG)", f"{ph.critical_density(Hinf):.4e} J m⁻³", "identity, not a test")
t_age = 13.8e9 * 3.15576e7
R = c / Hinf
row("de Sitter floor Nδ²/π over 13.8 Gyr", f"{t_age * c * l_P / (2 * math.pi * R**2):.2e}",
    "≈ 10⁻⁶² (§30.3)")

(ROOT / "results.md").write_text("# Results\n\nGenerated by `scripts/run_all.py`.\n\n"
                                 + "\n".join(out) + "\n")
print("\n".join(out))
