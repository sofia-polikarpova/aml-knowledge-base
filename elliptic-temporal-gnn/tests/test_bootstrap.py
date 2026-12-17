import numpy as np

from src.evaluation.bootstrap import bootstrap_group


def test_perfect_predictions_and_no_positives():
    y = np.array([0] * 80 + [1] * 20)
    P = np.vstack([y.astype(float), y.astype(float)])
    r = bootstrap_group(y, P, n_boot=50)
    assert r["n_illicit"] == 20 and r["pr_auc"][0] == 1.0 and r["f1"][0] == 1.0
    assert r["pr_auc"][1] <= r["pr_auc"][0] <= r["pr_auc"][2]
    r0 = bootstrap_group(np.zeros(10, dtype=int), np.random.rand(1, 10), n_boot=10)
    assert np.isnan(r0["f1"][0])
