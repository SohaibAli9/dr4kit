"""Optional replication with the paper's influence archive supplied separately.

DR4KIT_INFLUENCE=/path/to/p5_cepheid_l26_influence.npz pytest tests/paper_covariance.py
"""

import json
import os
from pathlib import Path

import numpy as np

from dr4kit import propagate


def test_paper_systematics():
    expected = json.loads((Path(__file__).parent / "fixtures/paper.json").read_text())[
        "covariance"
    ]
    with np.load(os.environ["DR4KIT_INFLUENCE"]) as data:

        def inputs(prefix):
            return tuple(
                data[prefix + "_" + key] for key in ("L_cosl", "ra", "dec", "g")
            )

        tr, sk = inputs("tr"), inputs("sk")
    # The original arccos(dot) self-angles contribute a few parts per billion.
    for args, sample in [(tr, "trentin"), (sk, "skowron")]:
        se = np.sqrt(propagate(*args)[0, 0])
        np.testing.assert_allclose(se, expected[f"sd_{sample}_uas"], rtol=0, atol=2e-9)
    np.testing.assert_allclose(
        propagate(*tr, other=sk)[0, 0],
        expected["cov_trentin_skowron_uas2"],
        rtol=0,
        atol=1e-12,
    )
