"""동작 앞뒤에 멈춘 시간이 있을 때 점수 변화"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import p5_experiments as P
from utils import motion as M

SECONDS = [0, 0.25, 0.5, 1.0]


def hold(seq, seconds, fps=30):
    n = int(seconds * fps)
    return np.concatenate([np.repeat(seq[:1], n, 0), seq, np.repeat(seq[-1:], n, 0)])


def main():
    clips, cfg = M.load_clips(), P.EXPERIMENTS["E6"]
    y, fold = np.array([c["y"] for c in clips]), np.array([c["fold"] for c in clips])
    parts = P.build(clips, cfg)
    tests = {s: [M.lstm_input(M.clean(hold(c["xyz"], s))) for c in clips] for s in SECONDS}
    each = {s: [] for s in SECONDS}
    for seed in P.SEEDS:
        pred = {s: np.zeros(len(clips), int) for s in SECONDS}
        for k in P.FOLDS:
            tr, va = np.where(fold != k)[0], np.where(fold == k)[0]
            sets, rng = [[parts[n] for n in tr]], np.random.default_rng(seed)
            for _ in range(cfg["augment"]):
                sets.append(P.build([clips[n] for n in tr], cfg, rng))
            model = P.train(np.concatenate([p for s in sets for p in s]),
                            np.concatenate([[y[n]] * len(p) for s in sets for n, p in zip(tr, s)]),
                            cfg, seed)
            for s in SECONDS:
                pred[s][va] = P.predict(model, [tests[s][n] for n in va]).argmax(1)
        for s in SECONDS:
            each[s].append(P.scores(y, pred[s]))
    table = pd.DataFrame([{"앞뒤로 멈춘 시간(초)": s, **{
        k: round(float(np.mean([e[k] for e in each[s]])), 3)
        for k in ("macro_f1", "acc", "fooled", "reverse")}} for s in SECONDS])
    table.to_csv(ROOT / "results" / "trim.csv", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
