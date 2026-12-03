import torch

from src.data.elliptic import load_elliptic
from src.data.legacy_subgraph import build_legacy_subgraph, to_hetero, to_pyg
from src.models.gat import GAT
from src.models.gcn import GCN
from src.models.han import HANModel


def test_models_forward_shapes(fake_elliptic):
    raw = load_elliptic(fake_elliptic)
    assert raw.X.shape[1] == 165  # 166 в тексте = 165 признаков + номер среза
    sub = build_legacy_subgraph(raw, sample_size=500)
    d = to_pyg(sub)
    n = d.num_nodes
    assert GCN(165)(d.x, d.edge_index).shape == (n, 2)
    assert GAT(165)(d.x, d.edge_index).shape == (n, 2)
    h = to_hetero(d)
    assert HANModel(165, h.metadata())(h.x_dict, h.edge_index_dict).shape == (n, 2)


def test_oversized_sample_takes_all_labeled(fake_elliptic):
    raw = load_elliptic(fake_elliptic)
    n_labeled = int((raw.y != -1).sum())
    sub = build_legacy_subgraph(raw, sample_size=10 * n_labeled)
    assert len(sub["y"]) == n_labeled
