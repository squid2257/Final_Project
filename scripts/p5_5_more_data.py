"""학습 구간 51개를 추가하기 전과 후 비교 (E7)"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import p5_experiments as P
from p5_3_overhead import cross_validate
from utils import motion as M


def job(args):
    name, add = args
    clips = M.load_clips()
    old = [c for c in clips if c["batch"] == "1"]
    new = [c for c in clips if c["batch"] == "2"]
    n, result = len(old), {}
    y, pred = cross_validate(old, new, P.EXPERIMENTS[name], add)
    for part, idx in ((f"처음 {n}개", np.arange(n)), (f"새 {len(new)}개", np.arange(n, len(y))),
                      (f"전체 {len(y)}개", np.arange(len(y)))):
        each = [P.scores(y[idx], p[idx]) for p in pred]
        result[part] = {k: [round(float(f([e[k] for e in each])), 3) for f in (np.mean, np.std)]
                        for k in ("macro_f1", "acc", "fooled", "reverse")}
        result[part]["each_f1"] = [round(e["macro_f1"], 3) for e in each]
        if part.startswith("새"):        # 드리블이 없어 macro F1은 제외
            del result[part]["macro_f1"], result[part]["each_f1"]
        result[part]["cm_mean"] = np.mean([e["cm"] for e in each], 0).round(1).tolist()
    result["예측"] = {c["clip_id"]: [M.CLASSES[p] for p in pred[:, i]] for i, c in enumerate(old + new)}
    return f"{name} {'후' if add else '전'}", result


def main():
    jobs = [(name, add) for name in ("E0", "E4", "E5", "E6") for add in (False, True)]
    with ProcessPoolExecutor(4) as pool:
        out = dict(pool.map(job, jobs))
    for key, result in out.items():
        for part, r in result.items():
            if part != "예측":
                print(key, part, {k: v for k, v in r.items()})
    (ROOT / "results" / "more_data.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
