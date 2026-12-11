"""Обучение статичных моделей на одном графе (бакалаврский протокол и его варианты)."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from src.evaluation.metrics import compute_metrics
from src.evaluation.threshold import tune_threshold_f1
from .losses import balanced_class_weights


def _probs(logits):
    return F.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()


def train_node_classifier(model, forward, y, train_mask, val_mask, test_mask,
                          lr=0.005, weight_decay=5e-4, epochs=80, patience=15,
                          class_weights=None, verbose=True):
    """forward(model) -> логиты для ВСЕХ узлов.

    Режим с валидацией (в val_mask есть узлы): эпоха выбирается по PR-AUC на валидации,
    порог по F1 на валидации, тест считается один раз.
    Режим без валидации (val_mask пустая, как у Weber): обучение ровно `epochs` эпох,
    берётся последняя модель, порог фиксирован 0.5.

    class_weights: None -> 'balanced' по обучающей выборке; иначе пара (вес licit, вес illicit)."""
    dev = next(model.parameters()).device
    y = y.to(dev)
    train_mask, val_mask, test_mask = (m.to(dev) for m in (train_mask, val_mask, test_mask))
    if class_weights is None:
        w = balanced_class_weights(y[train_mask].cpu().numpy(), dev)
    else:
        w = torch.tensor(class_weights, dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    use_val = int(val_mask.sum()) > 0
    y_val = y[val_mask].cpu().numpy() if use_val else None
    best_state, best_score, best_val_probs, wait = deepcopy(model.state_dict()), -1.0, None, 0
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(forward(model)[train_mask], y[train_mask], weight=w)
        loss.backward()
        opt.step()

        if use_val:
            model.eval()
            with torch.no_grad():
                vp = _probs(forward(model)[val_mask])
            score = average_precision_score(y_val, vp)
            if score > best_score:
                best_score, best_state, best_val_probs, wait = score, deepcopy(model.state_dict()), vp.copy(), 0
            else:
                wait += 1
            if verbose and (epoch + 1) % 10 == 0:
                print(f"epoch {epoch+1:03d} loss={loss.item():.4f} val_pr_auc={score:.4f}")
            if wait >= patience:
                break
        elif verbose and (epoch + 1) % 100 == 0:
            print(f"epoch {epoch+1:04d} loss={loss.item():.4f}")

    if use_val:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tp_ = _probs(forward(model)[test_mask])
    if use_val:
        thr, val_f1 = tune_threshold_f1(y_val, best_val_probs)
    else:
        thr, val_f1, best_score = 0.5, float("nan"), float("nan")
    m = compute_metrics(y[test_mask].cpu().numpy(), tp_, thr)
    m.update(best_val_pr_auc=float(best_score), best_val_f1=float(val_f1))
    return model, m


def gnn_forward(data):
    return lambda model: model(data.x, data.edge_index)


def han_forward(hetero):
    return lambda model: model(hetero.x_dict, hetero.edge_index_dict)
