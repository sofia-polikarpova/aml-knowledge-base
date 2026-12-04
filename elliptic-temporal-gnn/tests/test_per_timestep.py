import numpy as np

from src.data.elliptic import load_elliptic
from src.data.temporal import build_temporal_dataset
from src.evaluation.per_timestep import per_step_metrics


def test_per_step_nan_when_no_illicit():
    ts = np.array([1, 1, 2, 2])
    y = np.array([1, 0, 0, 0])
    p = np.array([1, 0, 0, 1])
    df = per_step_metrics(ts, y, p)
    assert df.loc[df.step == 1, "f1"].iloc[0] == 1.0
    assert np.isnan(df.loc[df.step == 2, "f1"].iloc[0])


def test_temporal_dataset_features_and_scaling(fake_elliptic):
    raw = load_elliptic(fake_elliptic)
    d = build_temporal_dataset(raw, val_steps=0, features="local")
    assert d["X"].shape[1] == 93
    assert abs(d["X"][d["train"]].mean()) < 1e-3          # нормировка по обучающим
    assert d["val"].sum() == 0 and d["test"].sum() > 0
