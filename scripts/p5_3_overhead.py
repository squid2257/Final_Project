"""오버헤드 패스 14개를 패스에 넣었을 때와 뺐을 때 비교"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import p5_experiments as P
from utils import motion as M


def load_overhead():
    with open(ROOT / "data" / "overhead_sources.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["xyz"] = M.load_keypoints(ROOT / "data" / "overhead_keypoints" / f"{r['clip_id']}.npz")
        r["y"] = M.CLASSES.index("pass")
        r["fold"] = int(r["fold"])
    return rows


def cross_validate(base, extra, cfg, add):
    # add가 True일 때만 extra를 학습에 사용
    clips = base + extra
    parts = P.build(clips, cfg)
    y = np.array([c["y"] for c in clips])
    fold = np.array([c["fold"] for c in clips])
    use = np.array([True] * len(base) + [add] * len(extra))
    pred = np.zeros((len(P.SEEDS), len(clips)), int)
    for i, seed in enumerate(P.SEEDS):
        for k in P.FOLDS:
            tr, va = np.where((fold != k) & use)[0], np.where(fold == k)[0]
            sets, rng = [[parts[n] for n in tr]], np.random.default_rng(seed)
            for _ in range(cfg.get("augment", 0)):
                sets.append(P.build([clips[n] for n in tr], cfg, rng))
            model = P.train(np.concatenate([p for s in sets for p in s]),
                            np.concatenate([[y[n]] * len(p) for s in sets for n, p in zip(tr, s)]),
                            cfg, seed)
            pred[i, va] = P.predict(model, [parts[n] for n in va]).argmax(1)
    return y, pred


def main():
    base = [c for c in M.load_clips() if c["batch"] == "1"]
    extra = load_overhead()
    n, out = len(base), {}
    for name in ("E0", "E6"):
        for add in (False, True):
            y, pred = cross_validate(base, extra, P.EXPERIMENTS[name], add)
            def mean(part):
                each = [P.scores(y[part], p[part]) for p in pred]
                r = {k: round(float(np.mean([e[k] for e in each])), 3)
                     for k in ("macro_f1", "acc", "fooled", "reverse")}
                r["f1"] = {c: round(float(np.mean([e["f1"][c] for e in each])), 3) for c in M.CLASSES}
                r["cm_mean"] = np.mean([e["cm"] for e in each], 0).round(1).tolist()
                return r
            r = {
                "기존 148개": mean(np.arange(n)),
                "오버헤드 14개를 무엇이라 답했나 (시드 평균)":
                    {M.CLASSES[c]: round(v / len(P.SEEDS), 1) for c, v in Counter(pred[:, n:].ravel()).items()},
                "오버헤드 예측": {c["clip_id"]: [M.CLASSES[p] for p in pred[:, n + i]]
                             for i, c in enumerate(extra)},
            }
            if add:
                r["전체 162개"] = mean(np.arange(len(y)))
            out[f"{name} {'넣음' if add else '뺌'}"] = r
            print(name, "넣음" if add else "뺌", json.dumps(r, ensure_ascii=False))

    # 어깨 기준 손 높이 (몸통 길이 = 1)
    height = {}
    for c in base + extra:
        s = M.shoulder_based(M.postprocess(c["xyz"]))
        h = s[:, [4, 5], 1].mean(1)
        key = "overhead" if "overhead" in c["clip_id"] else c["label"]
        height.setdefault(key, []).append((h.max(), (h > 0.3).sum() / 30))
    out["손 최고 높이, 0.3보다 높이 머문 시간(초) 중앙값"] = {
        k: np.median(v, 0).round(2).tolist() for k, v in height.items()}
    print(out["손 최고 높이, 0.3보다 높이 머문 시간(초) 중앙값"])
    (ROOT / "results" / "overhead.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
