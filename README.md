# ccr-worldline-kernel

Numerical checks of the discrete worldline kernel in *Causal Capacity Relativity* (thesis §10.5 and §30.3).

A knot's present write takes a share of the relation to each of its own earlier writes. The share is spread evenly over the edge of the causal diamond between the two writes:

$$K(s) = \frac{1}{\sigma_{LB}\,\pi s^2} = \frac{4\ell_P^2}{\pi s^2},\qquad s_n = \text{interval to the } n\text{-th earlier write}.$$

Writes are $\Delta\tau = 2\ell_P/c$ apart. This repository sums $K$ directly over the discrete writes and checks every closed form the thesis takes from those sums. Nothing is fitted, and no continuum limit is taken before the sum is done.

## What is checked

| thesis | claim | where |
|---|---|---|
| (10.9) | On a straight worldline, $\sum_n 1/(\pi n^2) = \pi/6$, the same at every write and in every inertial frame | `inertial_weight` |
| (10.10) | Under constant proper acceleration, $s_n = 2\ell_P\sinh(n\varepsilon)/\varepsilon$ with $\varepsilon = a\Delta\tau/2c$, and the weight falls short by $-\varepsilon/\pi + \varepsilon^2/6\pi$ per write | `shortfall` |
| (10.11) | Shed at one write per $\Delta\tau$, the shortfall is a rate $a/2\pi c$; $\Delta\tau$ cancels, giving $k_BT_U = \hbar a/2\pi c$ | `physical.shed_rate` |
| (10.12) | Weighted by $\cos(n\omega\Delta\tau)$, the shortfall is the Bose–Einstein occupation at $T_U$ plus a flat lattice term $\varepsilon^2/6\pi$; it repeats with period $2\pi/\Delta\tau$ | `spectrum`, `bose_einstein` |
| §10.5 | A trial kernel $1/s^p$ gives a shortfall of order $a^{p-1}$ for $1<p<3$ and $a^2$ beyond; only $p=2$, an area count, is linear in $a$ | `shortfall_power` |
| (30.3)–(30.4) | On a comoving worldline inside a de Sitter horizon at $R$, the edge radius is $R\tanh(s/2R)$; the weight splits into the same shortfall with $\delta=\ell_P/R$ plus a floor $N\delta^2/\pi$, giving $k_BT_{dS} = \hbar H/2\pi$ | `desitter_weight_difference` |
| (30.5) | $E_{res} = 6\cdot\tfrac12 k_BT_{dS} = 3\hbar H_\infty/2\pi$, and $\sigma_{LB}E_{res}H_\infty/c = 3H_\infty^2c^2/8\pi G$ | `physical` |

## Results

Full table: [`results.md`](results.md). The main ones:

- **Spectrum (10.12).** The discrete sum matches Bose–Einstein at $T_U$ plus $\varepsilon^2/6\pi$ to within $3\times10^{-14}\,\varepsilon$ for $\varepsilon \in \lbrace 0.01, 0.1, 0.3 \rbrace$ and $\omega\Delta\tau$ up to $4\varepsilon$. That is double-precision round-off: the identity is exact below the ceiling $\omega \sim \pi/\Delta\tau$.
- **Shortfall (10.10).** It agrees with $-\varepsilon/\pi + \varepsilon^2/6\pi$ to 12 digits.
- **Kernel power.** The fitted order in $a$ is 0.50, 1.00, 1.50, 1.89 and 2.00 for $p$ = 1.5, 2, 2.5, 3 and 4. At $p=3$ the order falls short of 2 because of a log correction.
- **Cutoff.** The shed rate is $(a/2\pi c)(1-\varepsilon/6)$. At $a=g$, $\varepsilon/6 \approx 3\times10^{-52}$.
- **de Sitter.** With $H_\infty = H_0\sqrt{\Omega_\Lambda} = 55.78$ km s⁻¹ Mpc⁻¹, the outputs are:
  - $T_{dS} = 2.20\times10^{-30}$ K;
  - $E_{res} = 9.10\times10^{-53}$ J;
  - $\rho_\Lambda = 5.25\times10^{-10}$ J m⁻³;
  - a floor term of $1.2\times10^{-62}$ over 13.8 Gyr.

![spectrum](figures/spectrum.png)

![kernel power](figures/kernel_power.png)

![cutoff](figures/cutoff.png)

## What this does and does not show

**It does show** that the arithmetic from the kernel to the thermal results is exact. Summing $4\ell_P^2/\pi s^2$ over discrete writes gives the Unruh temperature, a thermal spectrum shape and the de Sitter temperature, with no continuum step, no fitted constant, and the cutoff $\Delta\tau$ cancelling. It also confirms that the exponent 2 is the only one that gives a temperature linear in acceleration.

**It does not test:**
- **The kernel itself.** The even sharing over the diamond edge is the thesis's input, not something computed here.
- **The step from a shed share to an energy.** One write carries $\hbar$; that is taken from Chapter 9.
- **Anything against experiment.** Neither $T_U$ nor $T_{dS}$ has been measured directly.
- **The $\rho_\Lambda$ match.** It is an identity: rim capacity priced at the rim's own temperature returns the critical density for any $H$. The thesis says so (§30.3).

**About the numerics.** The physical $\varepsilon$ is about $10^{-51}$, far below what floating-point sums can resolve. The sums are therefore run at $\varepsilon$ from $10^{-5}$ to $0.5$, where the identities are checked to round-off. The physical numbers come from the closed forms those checks confirm. The slowly decaying $1/n^2$ pieces are summed in closed form, $\sum\cos(nx)/n^2 = \pi^2/6 - \pi x/2 + x^2/4$, because naive or library series summation of the oscillating tail gives percent-level errors.

## Run

```bash
pip install -e ".[test]"
python scripts/run_all.py     # writes figures/ and results.md
pytest -q                     # 39 tests
```

Python ≥ 3.9 with numpy and matplotlib. The full run takes about a second.

## Layout

```
ccr_kernel/
  kernel.py      sums over earlier writes (dimensionless)
  physical.py    T_U, T_dS, E_res, rho_Lambda in SI
  constants.py   CODATA 2018
scripts/run_all.py
tests/test_kernel.py
```

## Reference

*Causal Capacity Relativity*, thesis draft 037: §10.5 (worldline kernel), Ch. 24 (horizon temperature), Ch. 30 (dark energy).
