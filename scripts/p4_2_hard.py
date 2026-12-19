"""점수에서 뺀 어려운 동작 12개에 대한 답 (results/hard.json)"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from p4_predict import MODELS, load_model
from utils import motion as M
from utils.training import SEEDS, predict_clip


def main():
    paths = sorted((ROOT / "data" / "hard_keypoints").rglob("*.npz"))
    raws = {p.stem: M.load_keypoints(p) for p in paths}
    out = {}
    for name, (_, to_input) in MODELS.items():
        models = [load_model(name, s) for s in SEEDS]
        out[name] = {}
        for clip, raw in raws.items():
            probs = np.stack([predict_clip(m, to_input(raw)) for m in models])
            out[name][clip] = {"pred": [M.CLASSES[k] for k in probs.argmax(1)],
                               "mean": probs.mean(0).round(3).tolist()}
            print(name, clip, out[name][clip]["pred"].count("shot"), "/ 10 슛")
    path = ROOT / "results" / "hard.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장:", path)


if __name__ == "__main__":
    main()
