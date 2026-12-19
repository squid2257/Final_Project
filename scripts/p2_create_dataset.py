"""모델 입력 만들기

mlp_seed*.npz : 원본 좌표를 30프레임씩 자름 (베이스라인)
lstm_seed*.npz: 후처리한 좌표를 60프레임으로 맞추고 증강 (최종 모델)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils import motion as M
from utils.training import SEEDS

CLEAN_DIR = ROOT / "data" / "clean_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"
AUGMENT = 8


def save(name, pieces, labels):
    X = np.concatenate(pieces).astype(np.float32)
    y = np.concatenate([[label] * len(p) for label, p in zip(labels, pieces)]).astype(np.int64)
    np.savez_compressed(OUTPUT_DIR / f"{name}.npz", X=X, y=y)
    print(f"{name}: X {X.shape}  동작별 {dict(zip(M.CLASSES, np.bincount(y).tolist()))}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clips = M.load_clips()
    y = [c["y"] for c in clips]
    cleaned = [np.load(CLEAN_DIR / c["label"] / f"{c['clip_id']}.npz")["xyz"] for c in clips]

    for seed in SEEDS:
        save(f"mlp_seed{seed}", [M.mlp_input(c["xyz"]) for c in clips], y)
        rng = np.random.default_rng(seed)
        pieces = [M.lstm_input(s) for s in cleaned]
        for _ in range(AUGMENT):
            pieces += [M.lstm_input(M.augment(s, rng)) for s in cleaned]
        save(f"lstm_seed{seed}", pieces, y * (AUGMENT + 1))

    (ROOT / "data" / "label.json").write_text(
        json.dumps({name: i for i, name in enumerate(M.CLASSES)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
