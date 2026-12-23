"""Lindegren et al. (2026) residual parallax covariance, Appendix E."""

import warnings
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.distance import cdist
from scipy.special import eval_legendre, j0

_Array = NDArray[np.float64]
_Sample = tuple[ArrayLike, ArrayLike, ArrayLike]
_Cross = tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike]


class _Sky(NamedTuple):
    xyz: _Array
    sa: _Array
    sb: _Array

    def tile(self, s: slice) -> "_Sky":
        return _Sky(self.xyz[s], self.sa[s], self.sb[s])


def _sky(ra_deg, dec_deg, g):
    ra, dec, g = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(v, float)) for v in (ra_deg, dec_deg, g))
    )
    if ra.ndim != 1 or not ra.size or not np.isfinite([ra, dec, g]).all():
        raise ValueError(
            "ra_deg, dec_deg and g must be finite scalars or nonempty vectors"
        )
    if np.any(np.abs(dec) > 90):
        raise ValueError("dec_deg must be between -90 and 90")
    a, d = np.radians(ra % 360), np.radians(dec)
    cos_d = np.where(np.abs(dec) == 90, 0.0, np.cos(d))
    xyz = np.column_stack((cos_d * np.cos(a), cos_d * np.sin(a), np.sin(d)))
    eps = np.radians(23.4392911)
    sin_beta = xyz[:, 2] * np.cos(eps) - xyz[:, 1] * np.sin(eps)
    # Assign equality to the high-latitude branch even after trig roundoff.
    low = np.abs(sin_beta) < np.sqrt(0.5) - 4 * np.finfo(float).eps
    with np.errstate(over="raise"):
        va = np.hypot(11, 10.0 ** (0.7 * (g - 17.96)))
        vb = np.hypot(3, 10.0 ** (0.7 * (g - 17.90)))
    return _Sky(
        xyz,
        np.sqrt(np.where(low, 1.4, 0.1) * va),
        np.sqrt(np.where(low, 2.5, 1.0) * vb),
    )


def _kernel(left: _Sky, right: _Sky, small_scale: bool) -> _Array:
    """E.14. Half-angle distances stay accurate near both zero and pi."""
    angle = 2 * np.arctan2(cdist(left.xyz, right.xyz), cdist(left.xyz, -right.xyz))
    x = np.cos(angle)
    deg = np.degrees(angle)
    a = (
        0.12 * eval_legendre(4, x)
        + 0.18 * eval_legendre(5, x)
        + 0.70 * eval_legendre(9, x) * np.exp(-deg / 20)
    )
    cov = np.outer(left.sa, right.sa) * a
    if small_scale:
        b = j0(6.37 * deg) * np.exp(-deg / 10)
        cov += np.outer(left.sb, right.sb) * b
    return cov


def _tiles(left, right, small_scale, size):
    """Cover both axes, calculating only one triangle for self-covariance."""
    for start in range(0, len(left.sa), size):
        i = slice(start, start + size)
        for col in range(start if left is right else 0, len(right.sa), size):
            j = slice(col, col + size)
            yield i, j, _kernel(left.tile(i), right.tile(j), small_scale)


def systematic_cov(
    ra_deg: ArrayLike,
    dec_deg: ArrayLike,
    g: ArrayLike,
    *,
    other: _Sample | None = None,
    small_scale: bool = True,
) -> _Array:
    """Dense E.14 residual covariance in uas^2 for ICRS degrees and G magnitudes.

    other=(ra2, dec2, g2) gives an N by M cross-block. small_scale=False
    omits B entirely. For a fit, propagate avoids allocating the dense result.
    """
    left = _sky(ra_deg, dec_deg, g)
    right = left if other is None else _sky(*other)
    shape = (len(left.sa), len(right.sa))
    if shape[0] * shape[1] * 8 >= 256 * 1024**2:
        warnings.warn(
            "Dense covariance requires at least 256 MiB. Consider propagate.",
            stacklevel=2,
        )
    result = np.empty(shape)
    for i, j, block in _tiles(left, right, small_scale, 512):
        result[i, j] = block
        if left is right and i != j:
            result[j, i] = block.T
    return result


def _weights(weights, n):
    w = np.atleast_2d(np.asarray(weights, float))
    if w.ndim != 2 or not w.size or w.shape[1] != n or not np.isfinite(w).all():
        raise ValueError(f"Expected finite weights with shape ({n},) or (p, {n})")
    return w


def propagate(
    weights: ArrayLike,
    ra_deg: ArrayLike,
    dec_deg: ArrayLike,
    g: ArrayLike,
    *,
    other: _Cross | None = None,
    small_scale: bool = True,
    block_size: int = 512,
) -> _Array:
    """Exact L V_sys L.T, or L V12 R.T for other=(R, ra2, dec2, g2).

    Signed weights have shape (N,) or (p,N). Results are always 2D.
    Same sky inputs as systematic_cov. Pairwise work is quadratic in N,
    with at most block_size by block_size entries in each kernel array.
    """
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, (int, np.integer))
        or block_size < 1
    ):
        raise ValueError("block_size must be a positive integer")
    left = _sky(ra_deg, dec_deg, g)
    lhs = _weights(weights, len(left.sa))
    if other is None:
        right, rhs = left, lhs
    else:
        r, ra2, dec2, g2 = other
        right = _sky(ra2, dec2, g2)
        rhs = _weights(r, len(right.sa))
    result = np.zeros((len(lhs), len(rhs)))
    for i, j, block in _tiles(left, right, small_scale, int(block_size)):
        part = lhs[:, i] @ block @ rhs[:, j].T
        result += part
        if left is right and i != j:
            result += part.T
    return (result + result.T) * 0.5 if left is right else result


def _positive(values, n, name):
    values = np.broadcast_to(np.asarray(values, float), (n,))
    if np.any(values <= 0) or not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite and positive")
    return values


def wls_weights(X: ArrayLike, sigma: ArrayLike) -> _Array:
    """Return the (p,N) influence matrix for full-rank design X and independent errors.

    sigma is a scalar or N positive standard errors. The SVD of the whitened
    design avoids squaring its condition number in the normal equations.
    """
    x = np.asarray(X, float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("X must be a finite nonempty matrix")
    s = _positive(sigma, len(x), "sigma")
    u, d, vt = np.linalg.svd(x / s[:, None], full_matrices=False)
    if len(d) < x.shape[1] or d[-1] <= d[0] * max(x.shape) * np.finfo(float).eps:
        raise ValueError("X must have full column rank")
    return ((vt.T / d) @ u.T) / s


def error_budget(
    weights: ArrayLike,
    ra_deg: ArrayLike,
    dec_deg: ArrayLike,
    g: ArrayLike,
    parallax_error_uas: ArrayLike,
    *,
    inflation: ArrayLike = 1.07,
    small_scale: bool = True,
    block_size: int = 512,
) -> dict[str, _Array]:
    """Propagate independent formal errors and the E.14 residual sky model.

    Eq. 26 scales each formal standard error by inflation (scalar or per
    star). Assume independence between those errors and the residual field.
    ESA's formal bias-fit covariance is separate and excluded. Covariances
    are matrices in uas^2 and standard errors are vectors in uas for
    dimensionless weights.
    """
    sky = propagate(
        weights, ra_deg, dec_deg, g, small_scale=small_scale, block_size=block_size
    )
    w = np.atleast_2d(np.asarray(weights, float))
    n = w.shape[1]
    sigma = _positive(parallax_error_uas, n, "parallax_error_uas") * _positive(
        inflation, n, "inflation"
    )
    scaled = w * sigma
    stat = scaled @ scaled.T
    result = {}
    for name, cov in (("stat", stat), ("sys", sky), ("total", stat + sky)):
        result["cov_" + name] = cov
        result["se_" + name] = np.sqrt(np.maximum(np.diag(cov), 0))
    return result
