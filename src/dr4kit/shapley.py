"""Exact Shapley contributions to a change in fitted parameters."""

from collections.abc import Callable, Hashable, Mapping
from math import comb

import numpy as np
from numpy.typing import ArrayLike, NDArray


def shapley(
    fit_fn: Callable[[NDArray[np.float64]], ArrayLike],
    parallax_uas: ArrayLike,
    components: Mapping[Hashable, ArrayLike],
) -> dict:
    """Fit raw minus each subset of same-shape correction vectors, in uas.

    fit_fn must use a fixed sample, return a finite scalar or vector of fixed
    length, and raise on failed convergence. K terms cost 2**K fits. The maximum
    absolute closure error measures arithmetic agreement, not uncertainty.
    """
    raw = np.asarray(parallax_uas, float)
    if raw.ndim != 1 or not raw.size or not np.isfinite(raw).all():
        raise ValueError("parallax_uas must be a nonempty finite vector")
    parts = {key: np.asarray(v, float) for key, v in components.items()}
    for key, value in parts.items():
        if value.shape != raw.shape or not np.isfinite(value).all():
            raise ValueError(f"Component {key!r} must be finite and match parallax_uas")
    k = len(parts)
    fits = []
    for mask in range(1 << k):
        correction = np.zeros_like(raw)
        for j, value in enumerate(parts.values()):
            if mask & (1 << j):
                correction += value
        result = np.array(fit_fn(raw - correction), dtype=float, copy=True)
        if result.ndim > 1 or not result.size or not np.isfinite(result).all():
            raise ValueError(
                f"Fit for subset {mask} must return a finite scalar or vector"
            )
        if fits and result.shape != fits[0].shape:
            raise ValueError(f"Fit changed shape for subset {mask}")
        fits.append(result[()])
    allocations = {}
    for j, key in enumerate(parts):
        bit = 1 << j
        allocations[key] = sum(
            (fits[m | bit] - fits[m]) / (k * comb(k - 1, m.bit_count()))
            for m in range(1 << k)
            if not m & bit
        )
    shift = fits[-1] - fits[0]
    return {
        "raw": fits[0],
        "corrected": fits[-1],
        "shift": shift,
        "allocations": allocations,
        "closure_error": float(np.max(np.abs(sum(allocations.values()) - shift))),
    }
