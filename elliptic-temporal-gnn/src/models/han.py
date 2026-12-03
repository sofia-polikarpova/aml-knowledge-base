import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HANConv


class HANModel(nn.Module):
    """Один тип узла и один тип ребра -> семантического внимания по мета-путям по сути нет."""

    def __init__(self, in_channels, metadata, hidden_channels=128, out_channels=2,
                 heads=4, dropout=0.5):
        super().__init__()
        self.han = HANConv(in_channels, hidden_channels, heads=heads, metadata=metadata)
        self.lin = nn.Linear(hidden_channels, out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_dict, edge_index_dict):
        h = F.relu(self.han(x_dict, edge_index_dict)["tx"])
        return self.lin(self.dropout(h))
