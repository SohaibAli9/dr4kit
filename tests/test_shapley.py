import json
from pathlib import Path

import numpy as np
import pytest

from dr4kit import bias_terms, shapley


@pytest.mark.parametrize(
    "sol,target,calls",
    [("A48_CY31", None, 64), ("A48_CY31", [-42, -45], 128), ("A48_HX30", None, 32)],
)
def test_exact_subsets(sol, target, calls):
    parts = bias_terms(
        [13, 15], 1.43, [42, 170], 5, solution=sol, archive_bias_uas=target
    )
    visited = []

    def fit(y):
        visited.append(y.copy())
        return (y[0] - y[1]) ** 2 / 1000

    y = np.array([100.0, 84.0])
    got = shapley(fit, y, parts)
    assert len(visited) == calls
    np.testing.assert_array_equal(visited[0], y)
    np.testing.assert_array_equal(visited[-1], y - sum(parts.values()))
    assert got["closure_error"] < 1e-13


def test_interaction():
    got = shapley(lambda y: y.prod(), [0, 0], {"x": [1, 0], "y": [0, 6]})
    assert got == {
        "raw": 0,
        "corrected": 6,
        "shift": 6,
        "allocations": {"x": 3, "y": 3},
        "closure_error": 0,
    }


@pytest.mark.parametrize("sample", ["trentin_416", "skowron_1259"])
def test_paper_nonlinear_fits(sample):
    # Rows are the paper's refitted (cos l, sin l) for each subset in bit order.
    # An indicator vector lets the callback retrieve a fit without any star data.
    fixtures = Path(__file__).parent / "fixtures"
    want = json.loads((fixtures / "paper.json").read_text())[sample]
    fits = np.loadtxt(fixtures / (sample + ".csv"), delimiter=",")
    keys = list(want["alloc_cosl"])
    got = shapley(
        lambda y: fits[int(-y @ (1 << np.arange(7)))],
        np.zeros(7),
        dict(zip(keys, np.eye(7))),
    )
    for field, ref in [("raw", "raw"), ("corrected", "cy31"), ("shift", "total_shift")]:
        np.testing.assert_allclose(
            got[field], want[ref + "_cosl_sinl"], rtol=0, atol=1e-13
        )
    for k in keys:
        np.testing.assert_allclose(
            got["allocations"][k],
            [want["alloc_cosl"][k], want["alloc_sinl"][k]],
            rtol=0,
            atol=1e-13,
        )
    assert got["closure_error"] < 1e-13


@pytest.mark.parametrize(
    "fit,y,part",
    [
        (sum, [np.nan], [1]),
        (sum, [0], [np.inf]),
        (sum, [0], [0, 1]),
        (lambda x: np.nan, [0], [1]),
        (lambda x: np.zeros(2) if x[0] else 1, [0], [1]),
        (lambda x: [], [0], [1]),
    ],
)
def test_invalid_fit(fit, y, part):
    with pytest.raises(ValueError):
        shapley(fit, y, {"a": part})
