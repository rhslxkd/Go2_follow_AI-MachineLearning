# scripts/p1_4_quality.py
# 실험 3: 근거리 품질 기준 — 학습에 쓰기 전에 자세가 왜곡된 프레임을 어떤 기준으로 거를까
#   학습용 기준: 같은 사람의 몸 크기는 거리와 상관없이 같아야 한다 (3D 다리 길이가 거리별로 일정한가)
#   조작: 거르는 기준 (없음 / 관절이 화면 안 / 2 m 이상만)
#   종속: 거리 구간 간 다리 길이 차이(%), 남는 프레임(%)
import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.p1_3_trajectory import load, torso_len, find_stops, STOPS_GT, CAL_STOP, TABLE_DIR, FIG_DIR

NAME = "h_35_wide"
KEY_JOINTS = [0, 11, 12, 23, 24, 25, 26, 27, 28]   # 코, 어깨, 엉덩이, 무릎, 발목
MARGIN = 0.02                                      # 화면 가장자리 2% 안쪽이어야 '보임'
NEAR = 2.0                                         # 근거리 기준 (m)
BINS = [("~2 m", 0, 2), ("2~4 m", 2, 4), ("4 m~", 4, 99)]


def leg_len(P3):
    """3D 다리 뼈 길이 (m): (엉덩이→무릎 + 무릎→발목)의 좌우 평균. 걷는 자세와 무관하게 일정해야 함"""
    seg = lambda a, b: np.linalg.norm(P3[:, a] - P3[:, b], axis=1)
    return 0.5 * (seg(23, 25) + seg(25, 27) + seg(24, 26) + seg(26, 28))


def save_plot(Z, leg, edge_ok):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 3))
    plt.scatter(Z[edge_ok], leg[edge_ok], s=6, label="all key joints in frame")
    plt.scatter(Z[~edge_ok], leg[~edge_ok], s=6, c="tab:red", label="joint at image edge")
    plt.axvline(NEAR, color="k", ls="--", lw=0.8)
    plt.xlabel("distance Z (m)"); plt.ylabel("3D hip-ankle length (m)")
    plt.title("pose distortion vs distance (h_35_wide)"); plt.legend(fontsize=8)
    plt.tight_layout(); os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(f"{FIG_DIR}/figure3_quality.png", dpi=150); plt.close()


def main():
    frames, P3, P2, target, W, H, fps = load(NAME)
    gts = STOPS_GT[NAME]
    L2D = torso_len(P2)
    stops = find_stops(L2D)
    K = np.median(CAL_STOP * L2D[slice(*stops[gts.index(CAL_STOP)])])
    Z = K / L2D                                    # p1_3과 같은 거리 추정
    leg = leg_len(P3)

    uv = P2 / np.array([W, H])                     # 0~1 화면 좌표
    edge_ok = ((uv[:, KEY_JOINTS] > MARGIN) & (uv[:, KEY_JOINTS] < 1 - MARGIN)).all(axis=(1, 2))
    criteria = {"없음": np.ones(len(Z), bool),
                "관절이 화면 안": edge_ok,
                f"{NEAR:.0f} m 이상만": Z >= NEAR}

    rows = []
    for cname, keep in criteria.items():
        meds = []
        for _, lo, hi in BINS:
            m = (Z >= lo) & (Z < hi) & keep
            meds.append(np.median(leg[m]) if m.any() else np.nan)
        row = {"기준": cname}
        row.update({f"다리 {b[0]}(m)": v for b, v in zip(BINS, meds)})
        row["구간 간 차이(%)"] = 100 * (np.nanmax(meds) - np.nanmin(meds)) / np.nanmin(meds)
        row["남는 프레임(%)"] = 100 * keep.mean()
        rows.append(row)

    df = pd.DataFrame(rows).round(3)
    print("Figure 3. 근거리 품질 기준 비교 (35 cm 광각)")
    print(df.to_string(index=False))
    os.makedirs(TABLE_DIR, exist_ok=True)
    df.to_csv(f"{TABLE_DIR}/figure3.csv", index=False, encoding="utf-8-sig")
    save_plot(Z, leg, edge_ok)

    # (선택) 근거리 프레임 표시 저장: 4쪽 결론에 "표시만"이라고 쓰려면 아래 두 줄의 주석을 풀어
    # PROC_DIR = os.path.join(ROOT, "data", "processed")
    # np.save(f"{PROC_DIR}/{NAME}_near.npy", Z < NEAR)   # 학습 때 근거리 프레임을 구분하는 표시


if __name__ == "__main__":
    main()