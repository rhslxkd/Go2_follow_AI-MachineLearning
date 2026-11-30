# ② 궤적 재생성: 화면 속 몸통 크기로 사람의 위치(앞뒤 Z, 좌우 X)를 복원 (35 cm 광각)
#   + 교차 검증: 사람 키와 무관한 '바닥 방식'(발 위치)으로도 거리를 계산해 비교
#   입력: data/raw_keypoints/{name}.npz (data, uv, width, height, fps)
#         data/processed/{name}_target.npy (제공 후처리 결과)
#   출력: data/processed/{name}_traj.npy, results/tables/figure2.csv, results/figures/{name}_Z.png
import os
import numpy as np
import pandas as pd
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
TABLE_DIR = os.path.join(ROOT, "results", "tables")
FIG_DIR = os.path.join(ROOT, "results", "figures")

CLIPS = ["h_35_wide"]                          # 실험 1에서 확정한 촬영 조건
OTHER_SETUP = ["h_35_normal", "h_90_normal"]   # 실험 1 전용 클립: 렌즈·높이가 달라 위 보정값을 쓸 수 없음
STOPS_GT = {"h_35_wide": [1.0, 3.0, 5.0]}      # 카메라~사람 거리(m). 3 m는 보정용, 1 m·5 m는 평가용
CAL_STOP = 3.0                                 # 보정 지점: 몸 전체가 보이는 3 m (1 m는 어깨가 잘림)
START_LINE = 1.0                               # 출발 위치(m). 궤적에서 0으로 둠
CAM_HEIGHT = 0.35                              # 카메라 렌즈 높이(m). 바닥 방식 확인용
SHOULDERS, HIPS, HEELS = [11, 12], [23, 24], [29, 30]
WIN = 15                                       # 0.5초 (30 fps)
STILL_TOL = 0.05                               # 1초 동안 화면 속 몸통 크기 변화가 5% 미만이면 '정지'


def load(name):
    npz = np.load(f"{RAW_KEYPOINT_DIR}/{name}.npz", allow_pickle=True)
    data = npz["data"].astype(float)
    frames = data[::33, 0].astype(int)
    P3 = data[:, 2:5].reshape(-1, 33, 3)       # 3D 좌표 (m)
    W, H = int(npz["width"]), int(npz["height"])
    P2 = npz["uv"] * np.array([W, H])          # 2D 좌표 (px)
    target = np.load(f"{PROCESSED_DIR}/{name}_target.npy")
    assert len(frames) == len(P2) == len(target), "프레임 수 불일치"
    return frames, P3, P2, target, W, H, float(npz["fps"])


def torso_len(P):
    """어깨 중심 ~ 엉덩이 중심 길이 (프레임별)"""
    return np.linalg.norm(P[:, SHOULDERS].mean(1) - P[:, HIPS].mean(1), axis=1)


def find_stops(L2D):
    """화면 속 몸통 크기가 1초 동안 거의 안 변하는 구간 = 정지 (가장 긴 3개, 시간순)"""
    m = pd.Series(L2D).rolling(WIN, center=True, min_periods=5).median().to_numpy()
    change = np.full(len(m), np.inf)
    change[WIN:-WIN] = np.abs(m[2 * WIN:] - m[:-2 * WIN]) / m[WIN:-WIN]
    segs, start = [], None
    for i, s in enumerate(np.append(change < STILL_TOL, False)):
        if s and start is None:
            start = i
        elif not s and start is not None:
            if i - start >= 2 * WIN:           # 1초 이상 정지
                segs.append((start, i))
            start = None
    return sorted(sorted(segs, key=lambda s: s[1] - s[0])[-3:])


def save_plot(name, t, Z, Zf, stops, gts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.figure(figsize=(8, 3))
    plt.plot(t, Z, lw=1.2, label="torso size")
    plt.plot(t, Zf, lw=0.8, alpha=0.6, label="floor (heel)")
    for (s, e), gt in zip(stops, gts):
        plt.axvspan(t[s], t[e - 1], alpha=0.15)
        plt.hlines(gt, t[s], t[e - 1], colors="k", linestyles="--")
    plt.xlabel("time (s)"); plt.ylabel("distance Z (m)"); plt.title(name); plt.legend(loc="upper left")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/{name}_Z.png", dpi=150); plt.close()


def main():
    rows = []
    for name in CLIPS:
        frames, P3, P2, target, W, H, fps = load(name)
        gts = STOPS_GT[name]
        L3D = np.median(torso_len(P3))                 # 실제 몸통 길이: 변하지 않으므로 클립 중앙값
        L2D = torso_len(P2)                            # 화면 속 몸통 길이 (px)
        stops = find_stops(L2D)
        if len(stops) != len(gts):
            print(f"⚠️ {name}: 정지 구간 {len(stops)}개 (예상 {len(gts)}개) → 그림 확인")
            if not stops:
                continue
        if len(stops) < len(gts):
            gts = gts[-len(stops):]                    # 가까운 정지가 검출 안 됐으면 먼 쪽부터 맞춤
        ci = gts.index(CAL_STOP)
        cal = slice(*stops[ci])

        # (1) 몸통 방식 (궤적에 사용): K = 거리 × 화면 속 몸통 길이
        K = np.median(CAL_STOP * L2D[cal])
        f = K / L3D                                    # 초점거리 (px)
        Z = K / L2D                                    # 앞뒤 거리 (m) = f·L3D/L2D
        X = (P2[:, HIPS, 0].mean(1) - W / 2) * Z / f   # 좌우 위치 (m), 화면 중심 기준

        # (2) 바닥 방식 (교차 검증): 발이 수평선(화면 가운데)에서 얼마나 아래에 있나 → 사람 키와 무관
        heel_v = P2[:, HEELS, 1].max(1)                # 바닥에 닿은(더 아래) 발뒤꿈치 (px)
        b = CAL_STOP * np.median(heel_v[cal] - H / 2)  # b = 거리 × (발 v − 수평선 v), 수평 카메라 가정
        Zf = np.full(len(heel_v), np.nan)
        below = heel_v > H / 2
        Zf[below] = b / (heel_v[below] - H / 2)        # 바닥 기준 거리 (m)

        row = {"조건": name, "f 몸통(px)": f, "f 바닥(px)": b / CAM_HEIGHT, "L3D(m)": L3D}
        for (s, e), gt in zip(stops, gts):
            row[f"{gt} m 몸통"] = np.median(Z[s:e])
            row[f"{gt} m 몸통 오차(m)"] = np.median(Z[s:e]) - gt
            row[f"{gt} m 몸통 떨림(cm)"] = 100 * Z[s:e].std()
            row[f"{gt} m 바닥"] = np.nanmedian(Zf[s:e])
            row[f"{gt} m 바닥 오차(m)"] = np.nanmedian(Zf[s:e]) - gt
        if len(stops) == len(gts):
            true_move = gts[-1] - gts[0]
            moved = np.median(Z[slice(*stops[-1])]) - np.median(Z[slice(*stops[0])])
            row["이동 오차: 복원 없음(m)"] = true_move    # 제자리걸음이라 이동 거리 전부가 오차
            row["이동 오차: 복원(m)"] = abs(moved - true_move)
        rows.append(row)

        traj = target.copy()                           # 제공 후처리 결과에 위치만 더함
        traj[:, :, 0] += X[:, None]
        traj[:, :, 2] += (Z - START_LINE)[:, None]     # 출발 위치(1 m)를 0으로
        np.save(f"{PROCESSED_DIR}/{name}_traj.npy", traj)
        save_plot(name, frames / fps, Z, Zf, stops, gts)

        # 나머지 클립 전부: 보정을 다시 하지 않고 위에서 구한 K, f 만 적용 (같은 사람, 같은 카메라·렌즈·해상도라는 전제)
        names = sorted(os.path.basename(p)[:-4] for p in glob(f"{RAW_KEYPOINT_DIR}/*.npz"))
        for name in [n for n in names if n not in CLIPS + OTHER_SETUP]:
            frames, P3, P2, target, W, H, fps = load(name)
            Z = K / torso_len(P2)
            X = (P2[:, HIPS, 0].mean(1) - W / 2) * Z / f
            traj = target.copy()
            traj[:, :, 0] += X[:, None]
            traj[:, :, 2] += (Z - START_LINE)[:, None]
            np.save(f"{PROCESSED_DIR}/{name}_traj.npy", traj)
            print(f"{name}: 보정값 재사용 → 거리 {Z.min():.2f}~{Z.max():.2f} m, 좌우 {X.min():.2f}~{X.max():.2f} m, {len(Z) / fps:.1f} s")

    df = pd.DataFrame(rows).round(3)
    print("Figure 2. 궤적 재생성 결과 (35 cm 광각)")
    print(df.T.to_string(header=False))
    os.makedirs(TABLE_DIR, exist_ok=True)
    df.to_csv(f"{TABLE_DIR}/figure2.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()