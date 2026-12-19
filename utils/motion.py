"""관절 파일 읽기, 전처리, 증강"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["dribble", "pass", "shot", "shotfake"]
LIMB_BONES = [(11, 13), (13, 15), (12, 14), (14, 16),
              (23, 25), (25, 27), (27, 29), (29, 31),
              (24, 26), (26, 28), (28, 30), (30, 32)]


def load_clips():
    with open(ROOT / "data" / "sources.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["xyz"] = load_keypoints(
            ROOT / "data" / "raw_keypoints" / r["label"] / f"{r['clip_id']}.npz")
        r["y"] = CLASSES.index(r["label"])
        r["fold"] = int(r["fold"])
    return rows


def load_keypoints(path):
    return np.load(path)["data"].reshape(-1, 33, 6)[:, :, 2:5].astype(np.float32)


# 후처리 (지난 과제 코드 사용)
def smooth(seq, window=5):
    # Savitzky-Golay. 지난 과제의 11프레임은 빠른 손동작이 뭉개져서 5로 줄임
    half = window // 2
    x = np.arange(-half, half + 1)
    weight = np.linalg.pinv(np.vander(x, 3, increasing=True))[0]
    padded = np.pad(seq, [(half, half), (0, 0), (0, 0)], mode="edge")
    return sum(w * padded[i:i + len(seq)] for i, w in enumerate(weight)).astype(np.float32)


def set_length(new_parent, old_parent, old_child):
    direction = old_child - old_parent
    length = np.linalg.norm(direction, axis=1, keepdims=True)
    return new_parent + direction / np.maximum(length, 1e-6) * np.median(length)


def fix_bone_length(seq):
    # 뼈 길이를 영상 전체의 중앙값으로 고정
    out = seq.copy()
    for a, b in [(23, 24), (11, 12)]:
        center = (seq[:, a] + seq[:, b]) / 2
        out[:, a] = set_length(center, center, seq[:, a])
        out[:, b] = set_length(center, center, seq[:, b])
    for parent, child in LIMB_BONES:
        out[:, child] = set_length(out[:, parent], seq[:, parent], seq[:, child])
    for wrist, fingers in [(15, [17, 19, 21]), (16, [18, 20, 22])]:
        move = out[:, wrist] - seq[:, wrist]
        for f in fingers:
            out[:, f] = seq[:, f] + move
    return out


def fix_ground(seq):
    out = seq.copy()
    out[:, :, 1] -= seq[:, [29, 30, 31, 32], 1].min(axis=1)[:, None]
    return out


def postprocess(seq):
    return fix_ground(fix_bone_length(smooth(seq)))


def face_front(seq):
    # 프레임마다 돌리면 몸을 트는 동작이 사라져서 평균 각도로 한 번만 회전
    side = (seq[:, 11] - seq[:, 12]) + (seq[:, 23] - seq[:, 24])
    angle = np.arctan2(side[:, 2].sum(), side[:, 0].sum())
    c, s = np.cos(angle), np.sin(angle)
    out = seq.copy()
    out[:, :, 0] = c * seq[:, :, 0] + s * seq[:, :, 2]
    out[:, :, 2] = -s * seq[:, :, 0] + c * seq[:, :, 2]
    return out


BODY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]     # 어깨, 팔꿈치, 손목, 골반, 무릎, 발목


def shoulder_based(seq):
    # 어깨 중심을 원점으로 옮기고 몸통 길이로 나눔
    shoulder = (seq[:, 11] + seq[:, 12]) / 2
    hip = (seq[:, 23] + seq[:, 24]) / 2
    torso = np.median(np.linalg.norm(shoulder - hip, axis=1))
    return ((seq[:, BODY] - shoulder[:, None]) / torso).astype(np.float32)


def windows(seq, length=30, stride=15):
    # 짧은 영상은 마지막 자세로 채움
    if len(seq) < length:
        seq = np.concatenate([seq, np.repeat(seq[-1:], length - len(seq), 0)])
    return [seq[s:s + length] for s in range(0, len(seq) - length + 1, stride)]


def whole(seq, length=60):
    # 동작 전체를 length 프레임으로 맞춤
    old, new = np.linspace(0, 1, len(seq)), np.linspace(0, 1, length)
    flat = seq.reshape(len(seq), -1)
    out = np.stack([np.interp(new, old, flat[:, i]) for i in range(flat.shape[1])], 1)
    return [out.reshape(length, -1, 3).astype(np.float32)]


def clean(seq):
    return face_front(postprocess(seq))


def flatten(pieces):
    return np.stack([p.reshape(len(p), -1) for p in pieces])


def mlp_input(raw):
    # (조각 수, 30, 99)
    return flatten(windows(raw))


def lstm_input(cleaned):
    # (1, 60, 36)
    return flatten(whole(shoulder_based(cleaned)))


# 좌우 반전할 때 바꿀 관절 순서
MIRROR = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21,
          24, 23, 26, 25, 28, 27, 30, 29, 32, 31]


def augment(seq, rng):
    # 좌우 반전, 크기 ±10%, 방향 ±20도, 속도 변화
    if rng.random() < 0.5:
        seq = seq[:, MIRROR] * np.array([-1, 1, 1], np.float32)
    seq = seq * rng.uniform(0.9, 1.1)
    a = np.radians(rng.uniform(-20, 20))
    c, s = np.cos(a), np.sin(a)
    x, z = seq[:, :, 0].copy(), seq[:, :, 2].copy()
    seq = np.stack([c * x + s * z, seq[:, :, 1], -s * x + c * z], 2)
    t = np.linspace(0, 1, len(seq)) ** np.exp(rng.uniform(-0.25, 0.25))
    flat, base = seq.reshape(len(seq), -1), np.linspace(0, 1, len(seq))
    return np.stack([np.interp(t, base, flat[:, i]) for i in range(99)], 1)\
        .reshape(len(seq), 33, 3).astype(np.float32)
