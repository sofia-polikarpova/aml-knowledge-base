import numpy as np

from src.data.elliptic import load_elliptic
from src.data.temporal import fit_scaler_on_train, temporal_masks


def test_scaler_uses_only_train_nodes(fake_elliptic):
    raw = load_elliptic(fake_elliptic)
    tr, _, te = temporal_masks(raw.timesteps, raw.y)
    sc = fit_scaler_on_train(raw.X, tr)
    assert np.allclose(sc.mean_, raw.X[tr].mean(0), atol=1e-4)
    # если изменить тестовые признаки, нормировка не должна измениться
    X2 = raw.X.copy()
    X2[te] += 100
    assert np.allclose(fit_scaler_on_train(X2, tr).mean_, sc.mean_)


def test_test_steps_have_no_effect_on_threshold_inputs(fake_elliptic):
    raw = load_elliptic(fake_elliptic)
    _, va, te = temporal_masks(raw.timesteps, raw.y)
    assert raw.timesteps[va].max() < raw.timesteps[te].min()
