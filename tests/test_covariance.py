import numpy as np
import pytest
from numpy.polynomial.legendre import legval
from scipy.special import j0

import dr4kit.covariance as cov
from dr4kit import error_budget, propagate, systematic_cov, wls_weights


@pytest.mark.parametrize(
    "g,high,low", [(13, 2.02, 4.79), (18, 2.08, 4.85), (20, 5.71, 10.71)]
)
def test_table5(g, high, low):
    sd = np.sqrt(systematic_cov([270, 0], [66.56, 0], g).diagonal())
    np.testing.assert_allclose(sd, [high, low], rtol=0, atol=0.005)


@pytest.mark.parametrize("sign", [-1, 1])
def test_ecliptic_transition(sign):
    beta = np.array([45 - 1e-8, 45, 45 + 1e-8])
    dec = sign * (beta - 23.4392911)
    diag = systematic_cov(270 if sign == 1 else 90, dec, 13).diagonal()
    np.testing.assert_allclose(np.sqrt(diag), [4.79, 2.02, 2.02], rtol=0, atol=0.005)


@pytest.mark.parametrize("dec", [0, 90, -90])
def test_identical_positions_and_poles(dec):
    ra = [0, 360, -360] if not dec else [0, 104, 219]
    matrix = systematic_cov(ra, dec, 14)
    np.testing.assert_array_equal(matrix, np.full((3, 3), matrix[0, 0]))
    assert propagate([1, -1, 0], ra, dec, 14, block_size=1)[0, 0] == 0.0


@pytest.mark.parametrize("angle", [1e-8, 0.12, 23.0, 90.0, 179.999999, 180.0])
@pytest.mark.parametrize("small", [False, True])
def test_equator_against_independent_e14(angle, small):
    # At dec=0, separation is delta RA and both ecliptic latitudes are low.
    p = legval(
        np.cos(np.radians(angle)),
        [0, 0, 0, 0, 0.12, 0.18, 0, 0, 0, 0.70 * np.exp(-angle / 20)],
    )
    va = 1.4 * np.sqrt(121 + 10 ** (1.4 * (18 - 17.96)))
    vb = 2.5 * np.sqrt(9 + 10 ** (1.4 * (18 - 17.90)))
    expected = va * p + (vb * j0(6.37 * angle) * np.exp(-angle / 10) if small else 0)
    matrix = systematic_cov([0, angle], 0, 18, small_scale=small)
    np.testing.assert_allclose(matrix[0, 1], expected, atol=2e-13, rtol=0)
    if angle == 1e-8:
        assert matrix[0, 0] > matrix[0, 1]


@pytest.mark.parametrize("compact", [False, True])
def test_psd_and_signed_projection(compact):
    rng = np.random.default_rng(23)
    n = 123
    if compact:
        ra, dec = rng.uniform(-0.5, 0.5, (2, n))
    else:
        ra = rng.uniform(0, 360, n)
        dec = np.degrees(np.arcsin(rng.uniform(-1, 1, n)))
    args = ra, dec, rng.uniform(11, 20, n)
    v = systematic_cov(*args)
    np.testing.assert_array_equal(v, v.T)
    assert np.linalg.eigvalsh(v).min() >= -1e-11
    w = rng.normal(size=(3, n)) / n
    got = propagate(w, *args, block_size=17)
    np.testing.assert_array_equal(got, got.T)
    np.testing.assert_allclose(got, w @ v @ w.T, atol=1e-13, rtol=0)


@pytest.mark.parametrize("small", [False, True])
def test_cross_block(small):
    a = ([10, 130, 0], [-45, 11, 90], 14)
    b = ([130, 181], [11, -89], [18, 19])
    l = np.array([1, -1, 0.5])
    r = np.array([[0.2, 0.8], [-1, 1]])
    ab = systematic_cov(*a, other=b, small_scale=small)
    np.testing.assert_array_equal(ab, systematic_cov(*b, other=a, small_scale=small).T)
    lr = propagate(l, *a, other=(r, *b), small_scale=small, block_size=1)
    rl = propagate(r, *b, other=(l, *a), small_scale=small, block_size=2)
    assert lr.shape == (1, 2)
    np.testing.assert_allclose(lr, l[None] @ ab @ r.T, atol=1e-13)
    np.testing.assert_allclose(lr, rl.T, atol=1e-13)


def test_compact_3000(monkeypatch):
    n = 3000
    u, v = np.random.default_rng(42).uniform(-0.1, 0.1, (2, n))
    args = 266.405 + u, -28.936 + v, 14
    w = np.full(n, 1 / n)
    dense = systematic_cov(*args)
    np.testing.assert_array_equal(dense, dense.T)
    exact = w @ dense @ w
    del dense
    calls = []
    original = cov._kernel

    def check(a, b, small):
        calls.append((len(a.sa), len(b.sa)))
        return original(a, b, small)

    monkeypatch.setattr(cov, "_kernel", check)
    tiled = propagate(w, *args)
    assert calls and max(max(t) for t in calls) <= 512
    assert tiled.shape == (1, 1)
    assert tiled[0, 0] == pytest.approx(exact, rel=1e-13)
    floor = np.sqrt(exact)
    assert floor == pytest.approx(4.68377189905826, abs=1e-12)
    legacy = 3.92460191  # frozen research result on exactly this sample
    assert 0.16 < 1 - legacy / floor < 0.17
    print(
        f"Compact N={n}: dense {floor:.12f}, tiled {np.sqrt(tiled[0, 0]):.12f}, legacy {legacy} uas"
    )


def test_wls_and_budget():
    x = np.column_stack([np.ones(5), [-2, 1, -1, 0, 2]])
    sigma = np.arange(1.0, 6)
    w = wls_weights(x, sigma)
    weights = np.diag(sigma**-2)
    np.testing.assert_allclose(
        w, np.linalg.solve(x.T @ weights @ x, x.T @ weights), atol=1e-14
    )
    args = np.arange(5), 0, 13
    out = error_budget(w, *args, sigma, block_size=2)
    stat = w @ np.diag((1.07 * sigma) ** 2) @ w.T
    sky = w @ systematic_cov(*args) @ w.T
    for name, c in [("stat", stat), ("sys", sky), ("total", stat + sky)]:
        np.testing.assert_allclose(out["cov_" + name], c, atol=1e-13)
        np.testing.assert_allclose(out["se_" + name], np.sqrt(c.diagonal()))
    one = error_budget(w[0], *args, sigma, inflation=1)
    assert one["se_stat"].shape == (1,)
    assert one["se_stat"][0] * 1.07 == pytest.approx(out["se_stat"][0])
    assert one["se_sys"][0] == pytest.approx(out["se_sys"][0])


@pytest.mark.parametrize("size", [0, -2, 1.5, True])
def test_bad_tiles(size):
    with pytest.raises(ValueError):
        propagate([1], 1, 2, 13, block_size=size)


@pytest.mark.parametrize(
    "fn,args",
    [
        (propagate, ([1, 1], 1, 2, 13)),
        (propagate, ([np.nan], 1, 2, 13)),
        (systematic_cov, ([1, 2], [0, 0, 0], 15)),
        (systematic_cov, (10, 91, 15)),
        (systematic_cov, (10, 0, np.nan)),
        (systematic_cov, ([], [], [])),
        (wls_weights, ([[1, 1], [1, 1]], [1, 2])),
        (wls_weights, ([[1], [1]], [1, 0])),
        (error_budget, ([1], 1, 0, 14, -1)),
        (error_budget, ([1], 1, 0, 14, np.nan)),
    ],
)
def test_invalid_inputs(fn, args):
    with pytest.raises(ValueError):
        fn(*args)
