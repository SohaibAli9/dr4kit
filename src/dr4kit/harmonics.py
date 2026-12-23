"""Local L26 bias from the unmodified Lund University tables (see data/l26)."""

import warnings
from functools import lru_cache
from importlib.resources import files

import numpy as np
from numpy.typing import ArrayLike, NDArray

_Value = np.float64 | NDArray[np.float64]
_Key = tuple[int, int] | str


@lru_cache(maxsize=2)
def _load(solution: str):
    if solution not in ("A48_CY31", "A48_HX30"):
        raise ValueError(f"Unknown solution {solution!r}")
    data = files("dr4kit").joinpath("data").joinpath("l26")

    def read(name, columns=None):
        with data.joinpath(f"{name}_{solution}.csv").open("rb") as stream:
            return np.loadtxt(stream, delimiter=",", skiprows=1, usecols=columns)

    order, ref, low, high = read("nuEff", (1, 2, 3, 4))
    knots = read("knots", 1)
    rows = read("xValp")
    i, j, ell, m = rows[:, 1:5].astype(int).T
    coef = np.zeros((len(knots), int(order), 16))
    coef[i, j, ell * (ell + 1) + m] = rows[:, 5]
    active = tuple(dict.fromkeys(zip(j.tolist(), ell.tolist())))
    return knots, ref, low, high, coef, active


def _harmonics(ra, dec):
    """Unit-RMS real harmonics ordered by ell*(ell+1)+m through degree 3."""
    a, d = np.radians(ra), np.radians(dec)
    x, y, z = np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)
    r = np.sqrt
    return np.stack(
        [
            np.ones_like(x),
            r(3) * y,
            r(3) * z,
            r(3) * x,
            r(15) * x * y,
            r(15) * y * z,
            r(5) / 2 * (3 * z * z - 1),
            r(15) * x * z,
            r(15) / 2 * (x * x - y * y),
            r(35 / 8) * y * (3 * x * x - y * y),
            r(105) * x * y * z,
            r(21 / 8) * y * (5 * z * z - 1),
            r(7) / 2 * z * (5 * z * z - 3),
            r(21 / 8) * x * (5 * z * z - 1),
            r(105) / 2 * z * (x * x - y * y),
            r(35 / 8) * x * (x * x - 3 * y * y),
        ],
        axis=-1,
    )


def _evaluate(g, nu, ra, dec, solution, params, warn_clip):
    knots, ref, low, high, coef, active = _load(solution)
    g, nu, ra, dec, params = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (g, nu, ra, dec, params))
    )
    if np.any(~np.isnan(params) & ~np.isin(params, (3, 31, 95))):
        raise ValueError("astrometric_params must be 3, 31 or 95")
    if np.any(np.isfinite(dec) & (np.abs(dec) > 90)):
        raise ValueError("dec_deg must be between -90 and 90")
    valid = np.isin(params, (31, 95)) & np.isfinite([g, nu, ra, dec]).all(axis=0)
    if warn_clip:
        for name, value, lo, hi in (
            ("G", g, knots[0], knots[-1]),
            ("nu_eff", nu, low, high),
        ):
            if np.any(valid & ((value < lo) | (value > hi))):
                warnings.warn(f"{solution} clips {name} to [{lo}, {hi}]", stacklevel=3)
    g = np.clip(g, knots[0], knots[-1])
    i = np.clip(np.searchsorted(knots, g, side="right") - 1, 0, len(knots) - 2)
    t = ((g - knots[i]) / (knots[i + 1] - knots[i]))[..., None, None]
    interp = (1 - t) * coef[i] + t * coef[i + 1]
    sky = _harmonics(np.where(valid, ra, 0), np.where(valid, dec, 0))
    degrees = np.add.reduceat(interp * sky[..., None, :], [0, 1, 4, 9], axis=-1)
    colour = (np.clip(nu, low, high) - ref) / 0.3
    powers = colour[..., None] ** np.arange(coef.shape[1])
    terms = np.where(valid[..., None, None], degrees * powers[..., None], np.nan)
    return terms, active


def bias(
    g: ArrayLike,
    nu_eff: ArrayLike,
    ra_deg: ArrayLike,
    dec_deg: ArrayLike,
    *,
    solution: str = "A48_CY31",
    astrometric_params: ArrayLike = 31,
    warn_clip: bool = True,
) -> _Value:
    """Return bias in uas to subtract once. Inputs broadcast in mag, um^-1 and ICRS degrees.

    Use nu_eff_used_in_astrometry for both 31 and 95. Missing inputs and
    two-parameter solutions (3) yield NaN. G and colour clamp to table limits.
    """
    terms, _ = _evaluate(
        g, nu_eff, ra_deg, dec_deg, solution, astrometric_params, warn_clip
    )
    return terms.sum(axis=(-2, -1))[()]


def bias_terms(
    g: ArrayLike,
    nu_eff: ArrayLike,
    ra_deg: ArrayLike,
    dec_deg: ArrayLike,
    *,
    solution: str = "A48_CY31",
    astrometric_params: ArrayLike = 31,
    archive_bias_uas: ArrayLike | None = None,
    force: bool = False,
    warn_clip: bool = True,
) -> dict[_Key, _Value]:
    """Split bias into active (colour order, degree) terms with the same units as bias.

    An archive target adds 'remainder' = target minus local sum. The DR4
    archive uses CY31. Set force=True only for a verified alternate target.
    """
    if archive_bias_uas is not None and solution != "A48_CY31" and not force:
        raise ValueError("Archive bias requires A48_CY31 unless force=True")
    terms, active = _evaluate(
        g, nu_eff, ra_deg, dec_deg, solution, astrometric_params, warn_clip
    )
    parts: dict[_Key, _Value] = {(j, ell): terms[..., j, ell][()] for j, ell in active}
    if archive_bias_uas is not None:
        target = np.broadcast_to(np.asarray(archive_bias_uas, float), terms.shape[:-2])
        parts["remainder"] = (target - sum(parts.values()))[()]
    return parts
