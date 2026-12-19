"""최종 모델 LSTM 학습"""
import sys
from pathlib import Path

import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class ActionLSTM(nn.Module):
    def __init__(self, input_size=36, hidden=64, num_classes=4):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])


if __name__ == "__main__":
    from utils.training import train_and_save
    train_and_save(ROOT / "data" / "dataset", ROOT / "checkpoints", "lstm",
                   lambda shape: ActionLSTM(shape[2]))
