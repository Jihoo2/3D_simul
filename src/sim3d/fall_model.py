import torch
import torch.nn as nn

FEAT_DIM = 51
CLASSES = ["normal", "falling", "fallen"]


class FallGRU(nn.Module):
    def __init__(self, dim=FEAT_DIM, hidden=128, classes=len(CLASSES)):
        super().__init__()
        self.inp = nn.Linear(dim, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Linear(hidden, classes)

    def forward(self, x):
        out, _ = self.gru(torch.relu(self.inp(x)))
        return self.head(out[:, -1])
