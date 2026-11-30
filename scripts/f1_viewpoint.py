# Figure 1: 촬영 조건(높이·렌즈)에 따른 MediaPipe 추출 품질 비교
import os
import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "results", "tables")

CLIPS = [("h_90_normal", "90 cm 일반"),
         ("h_35_normal", "35 cm 일반"),
         ("h_35_wide", "35 cm 광각")]
STILL_SEC = 3.0   # 시작 정지 구간 길이(초).

# MediaPipe 관절 번호
JOINTS = {"머리": [0], "어깨": [11, 12], "엉덩이": [23, 24],
          "무릎": [25, 26], "발목": [27, 28]}
ANKLES, FEET, HIPS = [27, 28], [31, 32], [23, 24]


def load_clip(name):
    data = np.load(f"{RAW_KEYPOINT_DIR}/{name}.npz", allow_pickle=True)["data"].astype(float)
    assert len(data) % 33 == 0, "33행 단위가 아님"
    frames = data[::33, 0].astype(int)        # 검출된 프레임 번호
    P = data[:, 2:6].reshape(-1, 33, 4)       # x, y(위쪽이 +), z, visibility
    return frames, P


def video_info(name):
    cap = cv2.VideoCapture(f"{RAW_VIDEO_DIR}/{name}.MOV")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return total, fps


def ankle_jitter_mm(frames, P, fps):
    """정지 구간 발목 위치의 2차 차분 크기 평균 (빠진 프레임을 건너뛰지 않게 연속 3프레임만 사용)"""
    m = frames < int(round(fps * STILL_SEC))
    f, A = frames[m], P[m][:, ANKLES, :3]
    ok = (f[2:] - f[1:-1] == 1) & (f[1:-1] - f[:-2] == 1)
    acc = A[2:] - 2 * A[1:-1] + A[:-2]
    return 1000 * np.linalg.norm(acc, axis=2)[ok].mean()


def main():
    rows = []
    for name, label in CLIPS:
        if not os.path.exists(f"{RAW_KEYPOINT_DIR}/{name}.npz"):
            print(f"⚠️ 건너뜀: {name}.npz 없음")
            continue
        frames, P = load_clip(name)
        total, fps = video_info(name)

        row = {"조건": label, "검출률(%)": 100 * len(frames) / total}
        for jname, ids in JOINTS.items():
            row[jname] = P[:, ids, 3].mean()                              # 평균 visibility
        row["떨림(mm)"] = ankle_jitter_mm(frames, P, fps)
        row["발 높이(m)"] = np.median(P[:, FEET, 1].min(axis=1))         # 지면 아래로 내려간 깊이
        hip = P[:, HIPS, :3].mean(axis=1)
        row["엉덩이 이동(mm)"] = 1000 * np.linalg.norm(
            hip[:, [0, 2]] - hip[0, [0, 2]], axis=1).max()                # 엉덩이 수평 이동
        row["프레임"] = f"{len(frames)}/{total}"
        rows.append(row)

    df = pd.DataFrame(rows).round(2)
    print("Figure 1. 촬영 조건별 MediaPipe 추출 품질")
    print(df.to_string(index=False))
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "figure1.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()