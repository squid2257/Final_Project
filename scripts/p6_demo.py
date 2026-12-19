"""테스트 영상에 예측 결과를 그려 results/demo.mp4로 저장 (영상 파일 필요)"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from p4_predict import load_model
from utils import motion as M

SEED, W, H, FPS = 42, 960, 1080, 30
FONT = "malgunbd.ttf"       # 맑은 고딕. 다른 OS에서는 설치된 한글 글꼴로 변경
CLIPS = """shot_t7 shotfake_t6 pass_t2 dribble_t5 shot_t4 shotfake_t2 dribble_t14 shotfake_t1 shot_t3
 shotfake_t8 dribble_t9 shotfake_t12 shot_t1 dribble_t3 shotfake_t4 shot_t11 pass_t1 shotfake_t5""".split()
HARD = ["passfake_t3", "overhead_t1", "overheadfake_t1"]     # 점수에서 뺀 동작
NAME = {"shot": "슛", "shotfake": "슛페이크", "pass": "패스", "dribble": "드리블",
        "passfake": "패스하는 척", "overhead": "오버헤드 패스", "overheadfake": "오버헤드 패스하는 척"}
COLOR = {"shot": (77, 163, 240), "shotfake": (245, 154, 54), "pass": (61, 189, 174), "dribble": (167, 139, 224)}
BACK, INK, SUB, LINE = (20, 24, 30), (240, 243, 246), (150, 160, 172), (52, 60, 70)
GREEN, RED = (62, 207, 112), (255, 88, 88)
BONES = [(11, 12), (23, 24), (11, 23), (12, 24), (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32)]
ARMS = [(11, 13), (13, 15), (12, 14), (14, 16)]


def font(size):
    return ImageFont.truetype(FONT, size)


def hide_face(img, joints, r):
    # 얼굴 모자이크
    x, y = joints[:11].mean(0)
    x0, y0, x1, y1 = [int(v) for v in (max(x - r, 0), max(y - r, 0), min(x + r, img.shape[1]), min(y + r, img.shape[0]))]
    if x1 > x0 and y1 > y0:
        small = cv2.resize(img[y0:y1, x0:x1], (5, 5), interpolation=cv2.INTER_AREA)
        img[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    return img


def blur_background(img, joints, size):
    # 몸과 공 주변만 남기고 배경 흐리게
    p, keep = [tuple(int(v) for v in q) for q in joints], np.zeros(img.shape[:2], np.float32)
    cv2.fillConvexPoly(keep, np.array([p[11], p[12], p[24], p[23]]), 1)
    for a, b in BONES + ARMS:
        cv2.line(keep, p[a], p[b], 1, int(0.40 * size))
    for k in (19, 20):
        cv2.circle(keep, p[k], int(0.38 * size), 1, -1)
    keep = cv2.GaussianBlur(keep, (0, 0), 8)[:, :, None]
    return (keep * img + (1 - keep) * cv2.GaussianBlur(img, (0, 0), 11)).astype(np.uint8)


def draw_bones(img, joints, thick=6):
    p = [tuple(int(v) for v in q) for q in joints]
    for bones, color in ((BONES, (235, 235, 235)), (ARMS, (54, 154, 245))):
        for a, b in bones:
            cv2.line(img, p[a], p[b], (30, 30, 30), thick + 4, cv2.LINE_AA)
            cv2.line(img, p[a], p[b], color, thick, cv2.LINE_AA)
    for k in (15, 16):
        cv2.circle(img, p[k], thick + 4, (255, 255, 255), -1, cv2.LINE_AA)
    return img


def fit(screen, video, box):
    # 사람이 화면에 차도록 확대 배율과 이동 거리 계산
    lo, hi = screen.min((0, 1)), screen.max((0, 1))
    k = (np.array(box) / ((hi - lo) * 1.25)).min()
    full = k * np.array([video.get(cv2.CAP_PROP_FRAME_WIDTH), video.get(cv2.CAP_PROP_FRAME_HEIGHT)])
    move = np.clip(np.array(box) / 2 - k * (lo + hi) / 2, np.minimum(box - full, 0), 0)
    return k, np.where(full > box, move, (box - full) / 2)


def read_frames(group, label, clip_id, box=(W, H)):
    screen = np.load(ROOT / f"data/{group}_keypoints/{label}/{clip_id}.npz")["screen"][:, :, :2]
    video, out = cv2.VideoCapture(str(ROOT / f"data/raw_videos/{group}/{label}/{clip_id}.mp4")), []
    k, move = fit(screen, video, box)
    torso = np.linalg.norm(screen[:, [11, 12]].mean(1) - screen[:, [23, 24]].mean(1), axis=1)
    size = np.percentile(torso, 90)
    for joints in screen:
        ok, img = video.read()
        img = cv2.warpAffine(hide_face(img, joints, 0.40 * size), np.array([[k, 0, move[0]], [0, k, move[1]]]),
                             box, flags=cv2.INTER_AREA, borderValue=BACK[::-1])
        joints = joints * k + move
        out.append(draw_bones(blur_background(img, joints, k * size), joints)[:, :, ::-1])
    return out


def confidence(model, raw):
    # 각 프레임까지만 보고 예측한 확률
    x = np.concatenate([M.lstm_input(M.clean(raw[:max(n, 5)])) for n in range(1, len(raw) + 1)])
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(x).float()), 1).numpy()


def panel(probs, t, label, speed):
    img = Image.new("RGB", (W, H), BACK)
    d, p, best = ImageDraw.Draw(img), probs[t], M.CLASSES[probs[t].argmax()]
    last, scored = t == len(probs) - 1, label in M.CLASSES
    color = (GREEN if best == label else RED) if scored else INK
    d.text((70, 60), "AI의 마지막 답" if last else "AI의 답 (지금까지의 동작만 보고)", SUB, font(32))
    d.text((70, 105), NAME[best], color, font(96))
    if last and scored:
        d.text((W - 70, 135), "맞음" if best == label else "틀림", color, font(60), anchor="ra")
    d.text((70, 250), f"실제 정답: {NAME[label]}" + ("" if scored else "  (점수 제외)"), INK, font(38))
    for i, c in enumerate(COLOR):
        y, v = 350 + i * 72, p[M.CLASSES.index(c)]
        d.text((70, y + 22), NAME[c], INK, font(34), anchor="lm")
        d.rounded_rectangle((250, y, 780, y + 44), 8, LINE)
        if v > 0.02:
            d.rounded_rectangle((250, y, 250 + 530 * v, y + 44), 8, COLOR[c])
        d.text((W - 70, y + 22), f"{v:.0%}", INK, font(34), anchor="rm")
    x0, y0, x1, y1 = 70, 730, W - 70, 970
    d.text((x0, y0 - 52), "시간에 따른 확신도", SUB, font(28))
    for y in (y0, (y0 + y1) / 2, y1):
        d.line((x0, y, x1, y), LINE, 2)
    xs = np.linspace(x0, x1, len(probs))
    for c in COLOR:
        ys = y1 - (y1 - y0) * probs[:t + 1, M.CLASSES.index(c)]
        if t:
            d.line([(x, y) for x, y in zip(xs, ys)], COLOR[c], 6, joint="curve")
        d.ellipse((xs[t] - 8, ys[-1] - 8, xs[t] + 8, ys[-1] + 8), COLOR[c])
    d.text((x0, y1 + 14), "시작", SUB, font(26)), d.text((x1, y1 + 14), "끝", SUB, font(26), anchor="ra")
    d.text((W / 2, y1 + 14), speed, SUB, font(26), anchor="ma")
    return np.array(img), color


def card(title, lines):
    img = Image.new("RGB", (2 * W, H), BACK)
    d = ImageDraw.Draw(img)
    d.text((W, 330), title, INK, font(84), anchor="mm")
    for i, (text, color) in enumerate(lines):
        d.text((W, 500 + i * 78), text, color, font(46), anchor="mm")
    return np.array(img)


def main():
    rows = {r["clip_id"]: r for r in csv.DictReader(open(ROOT / "data/test_sources.csv", encoding="utf-8-sig"))}
    model = load_model("lstm", SEED)
    path = ROOT / "results" / "demo.mp4"
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (2 * W, H))

    def write(img, times):
        for _ in range(times):
            video.write(img[:, :, ::-1])

    write(card("AI는 슛페이크에 속을까?", [(NAME[c], COLOR[c]) for c in COLOR]), 4 * FPS)
    write(card("직접 찍은 테스트 영상", [("맞힌 것과 틀린 것을 함께 보여 줍니다", SUB)]), 3 * FPS)
    for clip_id in CLIPS + HARD:
        group, label = rows[clip_id]["group"], rows[clip_id]["label"]
        if clip_id == HARD[0]:
            write(card("점수에 넣지 않은 어려운 동작", [("네 동작 중 어디에도 딱 맞지 않습니다", SUB)]), 3 * FPS)
        frames = read_frames(group, label, clip_id)
        probs = confidence(model, M.load_keypoints(ROOT / f"data/{group}_keypoints/{label}/{clip_id}.npz"))
        wrong = label in M.CLASSES and M.CLASSES[probs[-1].argmax()] != label
        slow = 1 if label == "dribble" else 2
        for times in [slow] + [4] * wrong:     # 틀린 영상은 느리게 한 번 더
            speed = {1: "원래 속도", 2: "0.5배속", 4: "0.25배속으로 다시 보기"}[times]
            for t, frame in enumerate(frames):
                right, color = panel(probs, t, label, speed)
                both = np.hstack([frame, right])
                if t == len(frames) - 1:
                    cv2.rectangle(both, (6, 6), (2 * W - 7, H - 7), color, 12)
                write(both, times + (FPS if t == len(frames) - 1 else 0))
        print(clip_id, NAME[label], "→", NAME[M.CLASSES[probs[-1].argmax()]], "(틀림)" if wrong else "")
    video.release()
    print("저장:", path)


if __name__ == "__main__":
    main()
