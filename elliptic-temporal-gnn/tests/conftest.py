import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def fake_elliptic(tmp_path_factory):
    """Маленький синтетический датасет в формате Elliptic: 49 срезов, рёбра только внутри среза."""
    rng = np.random.default_rng(0)
    d = tmp_path_factory.mktemp("elliptic")
    n_per, steps = 60, 49
    n = n_per * steps
    ids = np.arange(1000, 1000 + n)
    ts = np.repeat(np.arange(1, steps + 1), n_per)
    y = rng.choice(["1", "2", "unknown"], size=n, p=[0.1, 0.4, 0.5])
    X = rng.normal(size=(n, 165)) + (y == "1")[:, None] * 1.5
    pd.DataFrame(np.column_stack([ids, ts, X])).to_csv(d / "elliptic_txs_features.csv", header=False, index=False)
    pd.DataFrame({"txId": ids, "class": y}).to_csv(d / "elliptic_txs_classes.csv", index=False)
    e = []
    for s in range(steps):
        a = ids[s * n_per:(s + 1) * n_per]
        for _ in range(80):
            u, v = rng.choice(a, 2, replace=False)
            e.append((u, v))
    pd.DataFrame(e, columns=["txId1", "txId2"]).to_csv(d / "elliptic_txs_edgelist.csv", index=False)
    return d
