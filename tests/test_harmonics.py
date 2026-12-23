import hashlib
import json
from importlib.resources import files

import numpy as np
import pytest

import dr4kit as dk

# First three reference stars from ESA TestData/dr4data.parquet.
ROWS = (
    [20.100482940673828, 17.543621063232422, 20.2791805267334],
    [1.3531047105789185, 1.442631483078003, 1.4330860376358032],
    [44.09551388253654, 84.94990285290483, 295.822769032133],
    [28.654239394804858, 43.684328837780654, 2.7137114339688004],
)


def test_distribution():
    root = files("dr4kit")
    assert root.joinpath("py.typed").is_file()
    assert len(dk.__all__) == 7
    data = root.joinpath("data").joinpath("l26")
    provenance = json.loads(data.joinpath("provenance.json").read_text())
    assert provenance["commit"] == "ab787f24c23fb58b967324da62dc5039614b98e0"
    assert len(provenance["files"]) == 7
    for item in provenance["files"]:
        assert (
            hashlib.sha256(data.joinpath(item["path"]).read_bytes()).hexdigest()
            == item["sha256"]
        )


@pytest.mark.parametrize(
    "solution,research,esa",
    [
        (
            "A48_CY31",
            [-56.38219732107099, -57.316049739156966, -24.084443926228804],
            [-56.382230, -57.315238, -24.084799],
        ),
        (
            "A48_HX30",
            [-58.589284610651525, -55.737420453197224, -30.551021482585547],
            [-58.587910, -55.736154, -30.551780],
        ),
    ],
)
def test_reference(solution, research, esa):
    got = dk.bias(*ROWS, solution=solution)
    np.testing.assert_allclose(got, research, rtol=0, atol=3e-14)
    np.testing.assert_allclose(got, esa, rtol=0, atol=0.005)
    parts = dk.bias_terms(*ROWS, solution=solution)
    expected = {(0, k) for k in range(4)} | {(1, 0)}
    if solution == "A48_CY31":
        expected.add((1, 1))
    assert set(parts) == expected
    np.testing.assert_allclose(sum(parts.values()), got, rtol=0, atol=3e-14)


@pytest.mark.parametrize(
    "solution,gmin,cmin", [("A48_CY31", 11, 1.08), ("A48_HX30", 6, 1.1)]
)
def test_endpoints_and_clipping(solution, gmin, cmin):
    def evaluate(g, c, **kwargs):
        return dk.bias(g, c, 10, 20, solution=solution, **kwargs)

    expected = evaluate([gmin, 21], [cmin, 1.9])
    with pytest.warns(UserWarning, match="clips G"):
        np.testing.assert_array_equal(evaluate([3, 24], [cmin, 1.9]), expected)
    with pytest.warns(UserWarning, match="clips nu_eff"):
        np.testing.assert_array_equal(evaluate([gmin, 21], [1, 2]), expected)
    np.testing.assert_array_equal(evaluate([3, 24], [1, 2], warn_clip=False), expected)


@pytest.mark.parametrize("column", range(5))
def test_missing_blanks_every_term(column):
    args = [14, 1.3, 25, 30, 31]
    args[column] = np.nan
    assert np.isnan(dk.bias(*args[:4], astrometric_params=args[4]))
    assert all(
        np.isnan(x)
        for x in dk.bias_terms(*args[:4], astrometric_params=args[4]).values()
    )


def test_broadcast_and_solution_codes():
    got = dk.bias([[12], [18]], 1.5, 20, 10, astrometric_params=[31, 95, 3])
    assert got.shape == (2, 3) and np.isnan(got[:, 2]).all()
    np.testing.assert_array_equal(got[:, 0], got[:, 1])
    assert np.isscalar(dk.bias(12, 1.5, 20, 10))


@pytest.mark.parametrize(
    "kw",
    [
        {"solution": "missing"},
        {"astrometric_params": [31, 0, 95]},
        {"astrometric_params": 31.5},
    ],
)
def test_invalid_codes(kw):
    with pytest.raises(ValueError):
        dk.bias(*ROWS, **kw)


def test_archive_remainder():
    target = np.array([-56.0, -58.0, -24.0])
    kw = {"archive_bias_uas": target}
    np.testing.assert_allclose(sum(dk.bias_terms(*ROWS, **kw).values()), target)
    with pytest.raises(ValueError, match="A48_CY31"):
        dk.bias_terms(*ROWS, solution="A48_HX30", **kw)
    got = dk.bias_terms(*ROWS, solution="A48_HX30", force=True, **kw)
    assert "remainder" in got and (1, 1) not in got
    np.testing.assert_allclose(sum(got.values()), target)
