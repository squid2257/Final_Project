"""영상에서 관절 33개를 뽑아 npz로 저장 (영상 파일 필요)

제공 코드에서 바꾼 점
- 영상마다 MediaPipe를 새로 실행
- 사람을 못 찾은 프레임은 앞뒤 프레임으로 보간
- 모든 영상을 30fps로 맞춤
- 화면 좌표(2D)도 저장

python scripts/p1_create_raw_keypoints.py train
python scripts/p1_create_raw_keypoints.py test
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = ROOT / "data" / "raw_videos"
OUT_DIRS = {
    "train": ROOT / "data" / "raw_keypoints",
    "test": ROOT / "data" / "test_keypoints",
    "hard": ROOT / "data" / "hard_keypoints",
}
TARGET_FPS = 30
WARMUP = 10       # 첫 프레임을 반복해서 넣는 횟수
WORKERS = 6


def read_pose(video_path):
    # 사람을 못 찾은 프레임은 NaN
    import mediapipe as mp

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    world, screen = [], []

    with mp.solutions.pose.Pose(
        static_image_mode=False, model_complexity=2, smooth_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    ) as pose:
        first = True
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if first:
                for _ in range(WARMUP):
                    pose.process(rgb)
                first = False
            res = pose.process(rgb)
            if res.pose_world_landmarks:
                world.append([[p.x, -p.y, p.z, p.visibility]
                              for p in res.pose_world_landmarks.landmark])
                screen.append([[p.x * w, p.y * h, p.visibility]
                               for p in res.pose_landmarks.landmark])
            else:
                world.append(np.full((33, 4), np.nan))
                screen.append(np.full((33, 3), np.nan))
    cap.release()
    return np.asarray(world, float), np.asarray(screen, float), fps


def resample(values, times, new_times):
    # 선형 보간. NaN 프레임도 여기서 채움
    flat = values.reshape(len(values), -1)
    ok = np.isfinite(flat).all(axis=1)
    out = np.stack([np.interp(new_times, times[ok], flat[ok, i])
                    for i in range(flat.shape[1])], axis=1)
    return out.reshape(len(new_times), *values.shape[1:])


def longest_gap(found):
    gap = best = 0
    for f in found:
        gap = 0 if f else gap + 1
        best = max(best, gap)
    return best


def extract(job):
    video_path, out_path = job
    cv2.setNumThreads(1)
    world, screen, fps = read_pose(video_path)
    found = np.isfinite(world[:, 0, 0])
    if found.sum() < 2:
        return f"{video_path.stem},{len(world)},{fps:.2f},0,0,{len(world)}"

    times = np.arange(len(world)) / fps
    new_times = np.arange(int(round(len(world) / fps * TARGET_FPS))) / TARGET_FPS
    new_times = np.minimum(new_times, times[-1])
    world = resample(world, times, new_times)
    screen = resample(screen, times, new_times)

    T = len(world)
    rows = np.column_stack([np.repeat(np.arange(T), 33),
                            np.tile(np.arange(33), T),
                            world.reshape(-1, 4)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # data: frame, landmark, x, y, z, visibility
    np.savez_compressed(out_path, data=rows, screen=screen.astype(np.float32))
    return (f"{video_path.stem},{len(found)},{fps:.2f},{T},"
            f"{found.mean():.3f},{longest_gap(found)}")


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    videos = sorted((VIDEO_DIR / split).rglob("*.mp4"))
    jobs = [(v, OUT_DIRS[split] / v.relative_to(VIDEO_DIR / split).with_suffix(".npz"))
            for v in videos]
    print(f"{split}: 영상 {len(jobs)}개")
    with ProcessPoolExecutor(WORKERS) as pool:
        lines = list(pool.map(extract, jobs))
    log = ROOT / "results" / f"extract_{split}.csv"
    log.parent.mkdir(exist_ok=True)
    log.write_text("clip_id,src_frames,src_fps,frames_30fps,detect_rate,longest_gap\n"
                   + "\n".join(lines) + "\n", encoding="utf-8")
    print("저장:", log)


if __name__ == "__main__":
    main()
