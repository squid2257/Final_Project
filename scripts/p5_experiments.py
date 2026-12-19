"""E0~E6 교차검증 (채널 단위 4묶음, 시드 10개)

python scripts/p5_experiments.py            199구간 전부
python scripts/p5_experiments.py --first    처음 모은 148구간
python scripts/p5_experiments.py E5 E6      고른 실험만
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from p3_train_mlp import ActionMLP
from p3_2_train_lstm import ActionLSTM
from utils import motion as M
from utils import training as T

SEEDS = T.SEEDS
FOLDS = [1, 2, 3, 4]
SHOT, FAKE = M.CLASSES.index("shot"), M.CLASSES.index("shotfake")

EXPERIMENTS = {
    "E0": dict(prep=[], cut=M.windows, model="mlp", epochs=30),
    "E1": dict(prep=[M.postprocess], cut=M.windows, model="mlp", epochs=30),
    "E2": dict(prep=[M.postprocess, M.face_front], cut=M.windows, model="mlp", epochs=30),
    "E3": dict(prep=[M.postprocess, M.face_front], cut=M.whole, model="mlp", epochs=30),
    "E4": dict(prep=[M.postprocess, M.face_front], cut=M.whole, model="mlp", epochs=30,
               augment=8),
    "E5": dict(prep=[M.postprocess, M.face_front], cut=M.whole, model="lstm", epochs=30,
               augment=8),
    "E6": dict(prep=[M.postprocess, M.face_front], cut=M.whole, model="lstm", epochs=30,
               augment=8, feature=M.shoulder_based),
    # 추가 비교
    "E5_noaug": dict(prep=[M.postprocess, M.face_front], cut=M.whole, model="lstm", epochs=30),
    "E6_joints": dict(prep=[M.postprocess, M.face_front], cut=M.whole, model="lstm", epochs=30,
                      augment=8, feature=lambda seq: seq[:, M.BODY]),
    "E6_mlp": dict(prep=[M.postprocess, M.face_front], cut=M.whole, model="mlp", epochs=30,
                   augment=8, feature=M.shoulder_based),
    "E6_clip": dict(prep=[M.postprocess, M.face_front], cut=M.whole, model="lstm", epochs=30,
                    augment=8, feature=M.shoulder_based, clip=1.0),
}


def build(clips, cfg, rng=None):
    out = []
    for c in clips:
        seq = c["xyz"]
        for f in cfg["prep"]:
            seq = f(seq)
        if rng is not None:
            seq = M.augment(seq, rng)
        if "feature" in cfg:
            seq = cfg["feature"](seq)
        out.append(np.stack([w.reshape(len(w), -1) for w in cfg["cut"](seq)]))
    return out


def make_model(cfg, frames, size):
    if cfg["model"] == "mlp":
        return ActionMLP(frames * size, len(M.CLASSES))
    if cfg["model"] == "lstm":
        return ActionLSTM(size, 64, len(M.CLASSES))
    raise ValueError(cfg["model"])


def train(X, y, cfg, seed):
    return T.train(lambda: make_model(cfg, *X.shape[1:]), X, y, seed, cfg["epochs"],
                   cfg.get("clip"))


def predict(model, parts):
    return np.stack([T.predict_clip(model, p) for p in parts])


def scores(y, pred):
    cm = np.zeros((4, 4), int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    f1 = [2 * cm[k, k] / max(1, cm[k].sum() + cm[:, k].sum()) for k in range(4)]
    return dict(acc=float(np.trace(cm) / cm.sum()), macro_f1=float(np.mean(f1)),
                f1=dict(zip(M.CLASSES, map(float, f1))),
                fooled=float(cm[FAKE, SHOT] / cm[FAKE].sum()),
                reverse=float(cm[SHOT, FAKE] / cm[SHOT].sum()), cm=cm.tolist())


def run(name, clips, folder):
    cfg = EXPERIMENTS[name]
    parts = build(clips, cfg)
    y = np.array([c["y"] for c in clips])
    fold = np.array([c["fold"] for c in clips])
    probs = np.zeros((len(SEEDS), len(clips), 4))
    train_acc, fold_f1 = [], np.zeros((len(SEEDS), len(FOLDS)))

    for i, seed in enumerate(SEEDS):
        for j, k in enumerate(FOLDS):
            tr, va = np.where(fold != k)[0], np.where(fold == k)[0]
            sets = [[parts[n] for n in tr]]
            rng = np.random.default_rng(seed)
            for _ in range(cfg.get("augment", 0)):      # 학습 데이터만 증강
                sets.append(build([clips[n] for n in tr], cfg, rng))
            model = train(np.concatenate([p for s in sets for p in s]),
                          np.concatenate([[y[n]] * len(p) for s in sets for n, p in zip(tr, s)]),
                          cfg, seed)
            probs[i, va] = predict(model, [parts[n] for n in va])
            train_acc.append((predict(model, [parts[n] for n in tr]).argmax(1) == y[tr]).mean())
            fold_f1[i, j] = scores(y[va], probs[i, va].argmax(1))["macro_f1"]

    each = [scores(y, p.argmax(1)) for p in probs]
    result = dict(
        name=name, clips=len(clips), samples=int(sum(len(p) for p in parts)),
        params=sum(p.numel() for p in model.parameters()),
        train_acc=float(np.mean(train_acc)),
        **{k: [float(np.mean([e[k] for e in each])), float(np.std([e[k] for e in each]))]
           for k in ("acc", "macro_f1", "fooled", "reverse")},
        f1={c: float(np.mean([e["f1"][c] for e in each])) for c in M.CLASSES},
        fold_f1=fold_f1.mean(0).round(3).tolist(),
        cm_seed42=each[0]["cm"],
        cm_mean=np.mean([e["cm"] for e in each], 0).round(1).tolist(),
        each_f1=[round(e["macro_f1"], 4) for e in each],
        predictions={c["clip_id"]: [M.CLASSES[p] for p in probs[:, n].argmax(1)]
                     for n, c in enumerate(clips)},
        probs={c["clip_id"]: probs[:, n].mean(0).round(3).tolist() for n, c in enumerate(clips)},
    )
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    r = result
    print(f"{name}  정확도 {r['acc'][0]:.3f}±{r['acc'][1]:.3f}  macroF1 {r['macro_f1'][0]:.3f}±{r['macro_f1'][1]:.3f}  "
          f"속은 비율 {r['fooled'][0]:.3f}  반대 실수 {r['reverse'][0]:.3f}  학습 {r['train_acc']:.3f}  "
          f"묶음별 {r['fold_f1']}  조각 {r['samples']}  파라미터 {r['params']:,}")
    print("   F1", {k: round(v, 2) for k, v in r["f1"].items()}, " 혼동행렬(시드42)", r["cm_seed42"])


if __name__ == "__main__":
    clips, folder, names = M.load_clips(), ROOT / "results", sys.argv[1:]
    if "--first" in names:
        names.remove("--first")
        clips, folder = [c for c in clips if c["batch"] == "1"], folder / "first148"
    with ProcessPoolExecutor(4) as pool:
        for job in [pool.submit(run, n, clips, folder) for n in names or EXPERIMENTS]:
            job.result()
