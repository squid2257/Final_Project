"""실험 결과를 표로 정리 (--first: 148구간 결과)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils import motion as M

ORDER = ["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E5_noaug", "E6_mlp"]


def wrist_peak(seq):
    # 손목의 최고 속도
    return np.linalg.norm(np.diff(seq[:, [15, 16]], axis=0), axis=2).max()


def main():
    clips = M.load_clips()
    first = "--first" in sys.argv
    if first:
        clips = [c for c in clips if c["batch"] == "1"]
    label = {c["clip_id"]: c["label"] for c in clips}
    view = {c["clip_id"]: abs(int(float(c["view_deg"]))) for c in clips}
    out = ROOT / "results" / ("first148" if first else "")
    rows, errors = [], []
    for name in ORDER:
        r = json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
        pred = r["predictions"]

        def wrong(a, b):        # a를 b로 답한 개수
            return round(np.mean([sum(p[s] == b for c, p in pred.items() if label[c] == a)
                                  for s in range(len(next(iter(pred.values()))))]), 1)

        def by_view(lo, hi):
            return round(np.mean([x == label[c] for c, p in pred.items()
                                  if lo <= view[c] <= hi for x in p]), 2)

        rows.append(dict(
            name=name, macro_f1=round(r["macro_f1"][0], 3), f1_std=round(r["macro_f1"][1], 3),
            acc=round(r["acc"][0], 3), fooled=round(r["fooled"][0], 3),
            reverse=round(r["reverse"][0], 3), train_acc=round(r["train_acc"], 3),
            fake_to_shot=wrong("shotfake", "shot"), shot_to_fake=wrong("shot", "shotfake"),
            pass_to_fake=wrong("pass", "shotfake"), fake_to_pass=wrong("shotfake", "pass"),
            **{f"f1_{k}": round(v, 2) for k, v in r["f1"].items()},
            **{f"fold{i + 1}": v for i, v in enumerate(r["fold_f1"])},
            acc_front=by_view(0, 44), acc_side=by_view(45, 135), acc_back=by_view(136, 180),
            params=r["params"]))
        for c, p in pred.items():
            bad = sum(x != label[c] for x in p)
            if bad > len(p) / 2:
                errors.append(dict(name=name, clip_id=c, wrong=bad, seeds=len(p), answers=" ".join(p)))
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(errors).to_csv(out / "errors.csv", index=False)

    keep = [dict(window=w, label=c["label"],
                 keep=wrist_peak(M.smooth(c["xyz"], w)) / wrist_peak(c["xyz"]))
            for w in (5, 7, 9, 11) for c in clips]
    table = pd.DataFrame(keep).pivot_table("keep", "window", "label", "median").round(2)
    table.to_csv(out / "smoothing.csv")
    print(pd.DataFrame(rows).T.to_string(header=False))
    print(table)


if __name__ == "__main__":
    main()
