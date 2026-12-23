# dr4kit

Estimate how the Gaia DR4 parallax correction changes a fit and how much uncertainty nearby stars share. Version 0.1.0 runs offline with Python 3.10+, NumPy 1.24+ and SciPy 1.10+.

Install from this directory with `python -m pip install .`. For example, take the mean of three nearby stars.

```python
import numpy as np
import dr4kit as dk

ra, dec = [266.40, 266.41, 266.45], [-28.92, -28.93, -28.94]
g, nu = [13, 14, 15], [1.43, 1.50, 1.54]
raw, sigma = np.array([430., 460., 440.]), [12., 15., 18.]
L = dk.wls_weights(np.ones((3, 1)), sigma)
corrected = raw - dk.bias(g, nu, ra, dec)
budget = dk.error_budget(L, ra, dec, g, sigma)
print((L @ corrected)[0], budget["se_total"][0])  # mean and SE in µas
```

## Choosing the correction

Use ICRS degrees, G in magnitudes and `nu_eff_used_in_astrometry` in µm⁻¹ for both codes 31 and 95. Multiply archive parallaxes, errors and `tentative_parallax_bias` by 1,000 to convert mas to µas. **Subtract the bias once.** Prefer the archive value when available. Local evaluation with public photometric G can differ slightly.

- `bias(g, nu, ra, dec)` broadcasts inputs. Missing values and two-parameter solutions (3) yield NaN. Unsupported codes and unknown solutions raise `ValueError`. Remove invalid rows before fitting.
- The default `A48_CY31` clips G to [11, 21] and colour to [1.08, 1.90]. With `solution="A48_HX30"` the limits are [6, 21] and [1.10, 1.90]. Both functions warn on clipping unless you pass `warn_clip=False`.
- `parts = dk.bias_terms(g, nu, ra, dec, archive_bias_uas=z)` returns six CY31 terms keyed by (colour order, degree) plus the archive remainder. Omit the target for local terms alone. HX30 has five terms and lacks (1, 1). Only use `force=True` with HX30 if you have verified that the supplied target belongs to that solution.
- `dk.shapley(fit, raw, parts)` returns the raw and corrected fits, their shift, allocations and maximum closure error. A deterministic callback must keep the same sample and raise on failed convergence. K terms cost 2**K fits. A fixed linear fit gives each allocation directly as `-L @ component`. Closure measures arithmetic agreement alone.

## Budgeting the uncertainty

[ESA's software](https://github.com/esa/gaia-dr4-parallax-bias-correction/tree/ab787f24c23fb58b967324da62dc5039614b98e0) calculates formal uncertainty in the fitted bias. [Lindegren et al. (2026), Appendix E](https://doi.org/10.1051/0004-6361/202661211) model the residual sky pattern **after correction**. The two covariances answer different questions.

- `systematic_cov(ra, dec, g)` returns the dense E.14 matrix in µas². Pass `other=(ra2, dec2, g2)` for a rectangular block. Set `small_scale=False` to omit the entire B term.
- `propagate(L, ra, dec, g)` evaluates L V Lᵀ exactly at every sample size. Pass `other=(R, ra2, dec2, g2)` for L V₁₂ Rᵀ. Signed weights can have shape (N,) or (p, N). Results are always matrices. A difference needs both samples' weights with opposite signs. Time grows quadratically for a single sample. Both axes use tiles of at most `block_size=512` stars by default.
- `wls_weights(X, sigma)` maps observations to coefficients for a full-rank design and independent errors. Keep the signs and scale of each row. For nonlinear fits, using local influence weights makes the propagation a first-order estimate.
- `error_budget` scales each formal standard error by `inflation=1.07` (Eq. 26). It assumes independent measurement errors and independence from the residual field. It returns covariance matrices and standard-error vectors for `stat`, `sys` and `total`. It excludes formal bias-fit uncertainty and astrophysical model uncertainty.

**Limits.** Appendix E is tentative and can be unreliable beyond its calibration data. The bright-star extrapolation and the strength of the one-degree pattern near the ecliptic are particularly uncertain. Applying it to raw parallaxes requires an extra assumption. This package implements the existing correction. Neither ESA nor Gaia DPAC endorses it.

## Examples and checks

Read the [plane guide](docs/plane-parallaxes.md) or install `python -m pip install '.[examples]'` and open the [executed notebook](examples/plane_budget.ipynb) in Jupyter. Its synthetic sample needs no downloads.

Run `python -m pip install '.[test]'` and `python -m pytest`. Tests compare both solutions to ESA reference rows and the research evaluator, replay aggregate subset fits for two Cepheid samples, and check tiled propagation against dense matrices. The optional [paper covariance check](tests/paper_covariance.py) uses a separate research influence archive. No catalogue is bundled.

## Citation and rights

Cite [Lindegren et al. (2026)](https://doi.org/10.1051/0004-6361/202661211) and Sohaib Ali, *dr4kit*, version 0.1.0 ([CITATION.cff](CITATION.cff)). Contact Sohaib Ali at sohaib@olympuslabs.ink.

The original code uses the [MIT license](LICENSE). The six unmodified coefficient CSVs are copyright Lund University 2026 under [ESA-PL Permissive v2.5](src/dr4kit/data/l26/LICENSE.txt). See [NOTICE](NOTICE), [LEGAL](LEGAL), [changes](CHANGELOG.md) and [file hashes](src/dr4kit/data/l26/provenance.json).
