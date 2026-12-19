"""뽑은 관절의 품질 검사 (results/quality_*.csv)

python scripts/p1_3_check_keypoints.py test                숫자 표만
python scripts/p1_3_check_keypoints.py test <그림 폴더>     뼈대를 겹친 그림도 (영상 필요)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
KEY = {"train": "raw_keypoints", "test": "test_keypoints", "hard": "hard_keypoints"}
PAIRS = [(11, 12), (13, 14), (15, 16), (23, 24), (25, 26), (27, 28)]
BONES = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]
LEFT = [(11, 13), (13, 15), (23, 25), (25, 27), (27, 31), (11, 23)]
RIGHT = [(12, 14), (14, 16), (24, 26), (26, 28), (28, 32), (12, 24)]
MID = [(11, 12), (23, 24)]


def load(path):
    f = np.load(path)
    d = f["data"].reshape(-1, 33, 6)
    return d[:, :, 2:5], d[:, :, 5], f["screen"]


def metrics(xyz, vis, scr):
    s = scr[:, :, :2]
    size = np.median(np.linalg.norm((s[:, 11] + s[:, 12]) / 2 - (s[:, 23] + s[:, 24]) / 2, axis=1))
    # 좌우 뒤바뀜: 바로 앞 프레임의 반대쪽 관절에 더 가까워지면 1회
    swap = 0
    for a, b in PAIRS[:1] + PAIRS[3:4]:
        wide = np.linalg.norm(s[:-1, a] - s[:-1, b], axis=1) > 0.35 * size
        same = np.linalg.norm(s[1:, a] - s[:-1, a], axis=1) + np.linalg.norm(s[1:, b] - s[:-1, b], axis=1)
        cross = np.linalg.norm(s[1:, a] - s[:-1, b], axis=1) + np.linalg.norm(s[1:, b] - s[:-1, a], axis=1)
        swap += int((wide & (cross < same)).sum())
    body = (s[:, 11] + s[:, 12] + s[:, 23] + s[:, 24]) / 4
    jump = np.linalg.norm(np.diff(body, axis=0), axis=1).max() / size
    leg = np.linalg.norm(np.diff(s[:, [25, 26, 27, 28]], axis=0), axis=2).max() / size
    L = np.stack([np.linalg.norm(xyz[:, a] - xyz[:, b], axis=1) for a, b in BONES], 1)
    return dict(frames=len(s), person_px=round(float(size), 0), swap=swap,
                body_jump=round(float(jump), 2), leg_jump=round(float(leg), 2),
                bone_cv=round(float((L.std(0) / L.mean(0)).mean()), 3),
                wrist_vis=round(float(vis[:, [15, 16]].mean()), 2),
                ankle_vis=round(float(vis[:, [27, 28]].mean()), 2))


def strip(video, scr, n=9, box=170):
    """영상에서 n장을 고르게 뽑아 뼈대를 그린다 (왼쪽 빨강, 오른쪽 파랑)."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    pts = scr[:, :, :2]
    lo, hi = np.percentile(pts.reshape(-1, 2), [1, 99], axis=0)
    c, half = (lo + hi) / 2, max(hi - lo) * 0.62
    cells = []
    for k in np.linspace(0, len(scr) - 1, n).astype(int):
        img = frames[min(len(frames) - 1, int(round(k / 30 * fps)))].copy()
        t = max(1, int(half / 60))
        for group, color in [(LEFT, (60, 60, 255)), (RIGHT, (255, 140, 0)), (MID, (80, 255, 80))]:
            for a, b in group:
                cv2.line(img, tuple(map(int, pts[k, a])), tuple(map(int, pts[k, b])), color, t, cv2.LINE_AA)
        M = np.float32([[box / (2 * half), 0, box / 2 - c[0] * box / (2 * half)],
                        [0, box / (2 * half), box / 2 - c[1] * box / (2 * half)]])
        cells.append(cv2.warpAffine(img, M, (box, box), flags=cv2.INTER_AREA))
    return np.hstack(cells)


def main():
    split = sys.argv[1]
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    base = ROOT / "data" / KEY[split]
    paths = sorted(base.rglob("*.npz"), key=lambda p: (p.parent.name, int(p.stem.split("_")[-1].lstrip("t"))))
    rows, strips = [], []
    for p in paths:
        xyz, vis, scr = load(p)
        rows.append(dict(clip_id=p.stem, **metrics(xyz, vis, scr)))
        if out is None:
            continue
        s = strip(ROOT / "data" / "raw_videos" / split / p.relative_to(base).with_suffix(".mp4"), scr)
        bar = np.zeros((170, 110, 3), np.uint8)
        cv2.putText(bar, p.stem.split("_")[0], (4, 70), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, p.stem.split("_")[-1], (4, 110), 0, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
        strips.append(np.hstack([bar, s]))
    pd.DataFrame(rows).to_csv(ROOT / "results" / f"quality_{split}.csv", index=False)
    if out is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(strips), 8):
        cv2.imwrite(str(out / f"sheet_{i // 8:02d}.jpg"), np.vstack(strips[i:i + 8]))


if __name__ == "__main__":
    main()
