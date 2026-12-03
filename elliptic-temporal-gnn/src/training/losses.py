import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight


def balanced_class_weights(y_train, device=None) -> torch.Tensor:
    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=np.asarray(y_train))
    return torch.tensor(w, dtype=torch.float32, device=device)
