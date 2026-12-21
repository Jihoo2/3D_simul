import torch
import torch.nn as nn

FEAT_DIM = 51
CLASSES = ["normal", "falling", "fallen"]
FLOOR_CLASSES = CLASSES + ["floor"]   # floor: 넘어지지 않고 스스로 바닥에 앉거나 누움


class FallGRU(nn.Module):
    def __init__(self, dim=FEAT_DIM, hidden=128, classes=len(CLASSES)):
        super().__init__()
        self.inp = nn.Linear(dim, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Linear(hidden, classes)

    def forward(self, x):
        out, _ = self.gru(torch.relu(self.inp(x)))
        return self.head(out[:, -1])


# ---------- 모델 읽기 (쉼표로 여러 개 주면 앙상블) ----------
def load_single(weights, device):
    ckpt = torch.load(weights, map_location=device)
    model = FallGRU(classes=ckpt.get("classes", len(CLASSES))).to(device)
    model.load_state_dict(ckpt["state"])
    return model.eval()


class Ensemble(nn.Module):
    """시드만 다른 모델들의 확률 평균. 학습할 때마다 흔들리는 결과를 안정시킨다."""
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x):
        return torch.stack([m(x).softmax(1) for m in self.models]).mean(0)


def load_model(weights, device):
    models = [load_single(w, device) for w in str(weights).split(",")]
    return models[0] if len(models) == 1 else Ensemble(models).eval()
