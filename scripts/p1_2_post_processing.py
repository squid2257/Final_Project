"""관절 후처리: 스무딩, 뼈 길이 고정, 바닥 맞춤, 정면 맞춤"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils import motion as M

OUTPUT_DIR = ROOT / "data" / "clean_keypoints"


def main():
    clips = M.load_clips()
    for c in clips:
        out = OUTPUT_DIR / c["label"] / f"{c['clip_id']}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, xyz=M.clean(c["xyz"]))
    print(f"저장: {OUTPUT_DIR}  {len(clips)}개")


if __name__ == "__main__":
    main()
