"""학습한 모델로 동작 예측

파일 하나: python scripts/p4_predict.py data/test_keypoints/shot/shot_t1.npz
폴더 전체: python scripts/p4_predict.py data/test_keypoints
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from p3_2_train_lstm import ActionLSTM
from p3_train_mlp import ActionMLP
from p5_experiments import scores
from utils import motion as M
from utils.training import SEEDS, predict_clip

MODELS = {"mlp": (ActionMLP, M.mlp_input),
          "lstm": (ActionLSTM, lambda raw: M.lstm_input(M.clean(raw)))}


def load_model(name, seed):
    model = MODELS[name][0]()
    model.load_state_dict(torch.load(ROOT / "checkpoints" / f"{name}_seed{seed}.pth",
                                     map_location="cpu", weights_only=True))
    return model.eval()


def predict(name, seed, raw):
    return predict_clip(load_model(name, seed), MODELS[name][1](raw))


def show_one(path):
    raw = M.load_keypoints(path)
    for name in MODELS:
        p = predict(name, 42, raw)
        print(f"[{name}] {M.CLASSES[p.argmax()]}  "
              + "  ".join(f"{c} {v:.0%}" for c, v in zip(M.CLASSES, p)))


def evaluate(folder):
    paths = sorted(p for c in M.CLASSES for p in (folder / c).glob("*.npz"))
    if not paths:
        raise SystemExit(f"{folder} 안에 동작 이름 폴더와 관절 파일(npz)이 없음")
    y = np.array([M.CLASSES.index(p.parent.name) for p in paths])
    raws, out = [M.load_keypoints(p) for p in paths], {"clips": len(paths)}
    for name, (_, to_input) in MODELS.items():
        pieces = [to_input(r) for r in raws]
        models = [load_model(name, s) for s in SEEDS]
        probs = np.stack([[predict_clip(m, p) for p in pieces] for m in models])
        each = [scores(y, p.argmax(1)) for p in probs]
        mean = {k: [float(np.mean([e[k] for e in each])), float(np.std([e[k] for e in each]))]
                for k in ("acc", "macro_f1", "fooled", "reverse")}
        out[name] = dict(**mean, cm_seed42=each[0]["cm"],
                         predictions={p.stem: [M.CLASSES[k] for k in probs[:, i].argmax(1)]
                                      for i, p in enumerate(paths)},
                         probs_seed42={p.stem: probs[0, i].round(3).tolist()
                                       for i, p in enumerate(paths)})
        print(f"[{name}] 영상 {len(paths)}개  " + "  ".join(
            f"{t} {mean[k][0]:.3f}±{mean[k][1]:.3f}" for k, t in
            [("acc", "정확도"), ("macro_f1", "macro F1"), ("fooled", "속은 비율"), ("reverse", "반대 실수")]))
        print("  혼동 행렬(시드 42, 행=정답", M.CLASSES, ")", each[0]["cm"])
    path = ROOT / "results" / f"{folder.name.replace('_keypoints', '')}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장:", path)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    target = Path(sys.argv[1])
    evaluate(target) if target.is_dir() else show_one(target)
