# Using DR4 parallaxes in the Galactic plane? Here's the error to budget

For **3,000 stars at G = 14**, the model gives a shared error of **4.68 µas** on a compact cluster mean. Spread those stars around the Galactic plane and it falls to **0.62 µas**. Each pair of close neighbours samples nearly the same residual sky pattern. Adding neighbours shrinks the independent error much faster than the shared error.

| Synthetic footprint | Shared SE of the mean |
| --- | ---: |
| Cluster within ±0.1° in each coordinate | 4.68 µas |
| 10° field, ±5° in each coordinate | 3.38 µas |
| Full ring, equally spaced at Galactic latitude zero | 0.62 µas |

These are equal-weight examples from `dr4kit.propagate`. For the two fields, draw RA and Dec offsets uniformly around (266.405°, −28.936°) with `np.random.default_rng(42).uniform(-h, h, (2, 3000))`. The table gives the residual sky contribution alone. With 20 µas formal errors, the inflated independent contribution is 1.07 × 20 / √3000 = 0.39 µas in every row.

## Which uncertainty belongs in the fit?

ESA's formal covariance tells you how precisely the correction coefficients were fitted. [Lindegren et al. (2026), Appendix E](https://doi.org/10.1051/0004-6361/202661211) estimate the spatial errors left **after** correction. The budget below adds that residual variance to the inflated random variance, assuming independence. It excludes the formal covariance of the fitted correction.

Use the archive bias where available. Convert all three archive columns from mas to µas. With finite NumPy arrays, these five lines estimate a mean and its standard error.

```python
import dr4kit as dk
y = 1000 * (parallax - tentative_parallax_bias)
w = parallax_error**-2.0
b = dk.error_budget(w / w.sum(), ra, dec, g, 1000 * parallax_error)
print(w @ y / w.sum(), b["se_total"][0])
```

## Check how the correction changes your result

Report both raw and corrected fits. Check whether colour varies with Galactic longitude. In two Cepheid samples, a colour-independent dipole accounted for much of the change in the fitted cos(l) coefficient.

| Sample | Total shift | Dipole (0, 1) | Share |
| --- | ---: | ---: | ---: |
| Trentin, 416 stars | −6.55 µas | −4.79 µas | 73% |
| Skowron, 1,259 stars | −8.95 µas | −4.48 µas | 50% |

Those shares describe the correction. They cannot establish its accuracy. The quasar check was inconclusive at absolute Galactic latitudes of 5° to 15° and supports no claim closer to the plane. Appendix E extrapolates to bright stars. The one-degree pattern near the ecliptic also remains uncertain.

[Try the dipole notebook](../examples/plane_budget.ipynb). Cite Lindegren et al. for the model and [Ali, dr4kit 0.1.0](../CITATION.cff) for the calculation. The Cepheid results come from Ali, *Harmonic Decomposition and Galactic-Plane Limits on Gaia DR4 Parallax Zero-Point Residuals* (manuscript in preparation).
