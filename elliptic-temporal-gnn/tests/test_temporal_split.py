import numpy as np

from src.data.elliptic import load_elliptic
from src.data.temporal import snapshot, temporal_masks


def test_split_is_disjoint_and_ordered(fake_elliptic):
    raw = load_elliptic(fake_elliptic)
    tr, va, te = temporal_masks(raw.timesteps, raw.y)
    assert not (tr & va).any() and not (tr & te).any() and not (va & te).any()
    assert raw.timesteps[tr].max() < raw.timesteps[va].min()
    assert raw.timesteps[va].max() <= 34 < raw.timesteps[te].min()
    assert (raw.y[tr | va | te] != -1).all()


def test_snapshot_edges_stay_inside_step(fake_elliptic):
    raw = load_elliptic(fake_elliptic)
    nodes, ei = snapshot(raw, 10)
    assert (raw.timesteps[nodes] == 10).all()
    assert ei.max() < len(nodes)
