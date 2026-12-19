"""베이스라인 MLP 학습 (제공된 모델)"""
import sys
from pathlib import Path

import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=4):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":
    from utils.training import train_and_save
    train_and_save(ROOT / "data" / "dataset", ROOT / "checkpoints", "mlp", lambda shape: ActionMLP())
