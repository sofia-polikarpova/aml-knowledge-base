import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def compute_metrics(y_true, probs, threshold=0.5) -> dict:
    y_true = np.asarray(y_true)
    pred = (probs >= threshold).astype(int)
    out = {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "threshold": float(threshold),
        "f1_at_05": f1_score(y_true, (probs >= 0.5).astype(int), zero_division=0),
    }
    one_class = len(np.unique(y_true)) < 2
    out["pr_auc"] = np.nan if one_class else average_precision_score(y_true, probs)
    out["roc_auc"] = np.nan if one_class else roc_auc_score(y_true, probs)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    return out
