# scripts/p1_4_smoothing.py
# 실험 3: 복원한 궤적을 속도로 쓰려면 스무딩이 필요한가, 얼마나 세게 걸어야 하나
#   문제: 위치 떨림은 작아도(거리의 약 1.4%), 프레임 간 차이로 속도를 구하면 fps 배로 커져 걷는 중 속도가 크게 출렁인다
#   조작: 필터 강도 (없음 / 과거 프레임만 쓰는 지수 이동 평균, 시정수 TAUS)
#   종속: 걷는 중 속도 떨림(상위 5% / 중앙값), 정지 중 겉보기 속도 상위 5% (m/s), 걷는 중 지연 (ms)
#   과거 프레임만 쓰는 이유: 기말 과제가 0.5초 뒤 예측이라, 학습·테스트·로봇 실행에서 미래 프레임을 쓸 수 없다
import os
import sys
import numpy as np
import pandas as pd
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.p1_3_trajectory import load, torso_len, find_stops, STOPS_GT, SHOULDERS, WIN, PROCESSED_DIR, TABLE_DIR, FIG_DIR, CLIPS, OTHER_SETUP
NAME = "h_35_wide"
TAUS = [0.0, 0.1, 0.2, 0.3]      # 시정수 (초). 0 = 필터 없음
CHOSEN = 0.2                     # 저장할 강도: 결과 표를 보고 정한다


def ema(x, tau, fps):
    """과거 프레임만 쓰는 지수 이동 평균: y[t] = y[t-1] + a (x[t] - y[t-1]), a = 1 - exp(-1 / (fps tau))"""
    if tau <= 0:
        return x.copy()
    a = 1 - np.exp(-1 / (fps * tau))
    y = np.empty_like(x)
    y[0] = x[0]
    for t in range(1, len(x)):
        y[t] = y[t - 1] + a * (x[t] - y[t - 1])
    return y


def still_frames(P2, stops):
    """정지 구간 중 '진짜 서 있는' 프레임만: 앞 0.5초(감속)를 빼고, 몸을 돌리는 프레임(화면 속 어깨 폭이 10% 넘게 변함)을 뺀다"""
    sw = np.abs(P2[:, SHOULDERS[0], 0] - P2[:, SHOULDERS[1], 0])
    out = []
    for s, e in stops:
        idx = np.arange(s + WIN, e - 1)
        out.append(idx[np.abs(sw[idx] - np.median(sw[s:e])) < 0.1 * np.median(sw[s:e])])
    return out


def speed(root, fps):
    """프레임 간 수평 속도 크기 (m/s)"""
    return np.linalg.norm(np.diff(root, axis=0), axis=1) * fps


def save_plot(t, sp_raw, sp_smooth, stops, fps, df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3), gridspec_kw={"width_ratios": [1.5, 1]})
    a1.plot(t, sp_raw, lw=0.6, alpha=0.6, label="no filter")
    a1.plot(t, sp_smooth, lw=1.2, label=f"past-only EMA (tau = {CHOSEN} s)")
    for s, e in stops:
        a1.axvspan(s / fps, e / fps, alpha=0.15)
    a1.set_ylim(0, 2.6); a1.set_xlabel("time (s)"); a1.set_ylabel("root speed (m/s)")
    a1.set_title("speed over time, shaded = standing still", fontsize=10); a1.legend(fontsize=7)
    # 오른쪽: 필터 강도별 맞바꿈. 왼쪽 아래일수록 좋다 (지연이 짧고 떨림이 작음). 세로 점선 = 저장한 강도
    lag = df["걷는 중 지연(ms)"]
    for col, lab in [("걷는 중 속도 상위 5%(m/s)", "walking"), (f"{STOPS_GT[NAME][-1]:.0f} m 정지 속도 상위 5%(m/s)", "standing still")]:
        a2.plot(lag, df[col], "o-", label=lab)
        for x, y, tau in zip(lag, df[col], TAUS):
            a2.annotate("none" if tau == 0 else f"{tau} s", (x, y), textcoords="offset points", xytext=(4, 5), fontsize=7)
    a2.axvline(lag[TAUS.index(CHOSEN)], ls="--", lw=0.8, color="gray")
    a2.set_ylim(0, None); a2.set_xlim(-20, lag.max() * 1.2); a2.set_xlabel("delay (ms)"); a2.set_ylabel("speed top 5% (m/s)")
    a2.set_title("jitter vs delay by filter strength", fontsize=10); a2.legend(fontsize=7)
    plt.tight_layout(); os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(f"{FIG_DIR}/figure3_smoothing.png", dpi=150); plt.close()


def main():
    frames, P3, P2, target, W, H, fps = load(NAME)
    gts = STOPS_GT[NAME]
    stops = find_stops(torso_len(P2))
    assert len(stops) == len(gts), "정지 구간 수가 다름 → p1_3 그림 확인"
    traj = np.load(f"{PROCESSED_DIR}/{NAME}_traj.npy")
    root = (traj - target)[:, 0][:, [2, 0]]            # p1_3 이 더한 이동량만: [앞뒤, 좌우] (m)
    walks = [(stops[i][1], stops[i + 1][0]) for i in range(len(stops) - 1)]   # 정지 사이 = 걷는 구간
    stills = still_frames(P2, stops)
    walk_idx = np.concatenate([np.arange(s, e) for s, e in walks])

    rows, kept = [], {}
    for tau in TAUS:
        sm = np.stack([ema(root[:, 0], tau, fps), ema(root[:, 1], tau, fps)], 1)
        sp = speed(sm, fps)
        row = {"필터": "없음" if tau == 0 else f"EMA {tau:.1f} s"}
        row["걷는 중 속도 중앙값(m/s)"] = np.median(sp[walk_idx])
        row["걷는 중 속도 상위 5%(m/s)"] = np.percentile(sp[walk_idx], 95)
        for idx, gt in zip(stills, gts):
            row[f"{gt:.0f} m 정지 속도 상위 5%(m/s)"] = np.percentile(sp[idx], 95)
        lag = []                                       # 걷는 동안 필터 출력이 원본보다 뒤처진 거리 / 걷는 속도 = 지연 시간
        for s, e in walks:
            v = (root[e, 0] - root[s, 0]) / ((e - s) / fps)
            lag.append(np.median(root[s:e, 0] - sm[s:e, 0]) / v)
        row["걷는 중 지연(ms)"] = 1000 * np.mean(lag)
        rows.append(row); kept[tau] = (sm, sp)

    df = pd.DataFrame(rows).round(2)
    df["걷는 중 지연(ms)"] = df["걷는 중 지연(ms)"].round(0)
    print("Figure 3. 필터 강도별 속도 떨림과 지연 (35 cm 광각)")
    print(df.to_string(index=False))
    print("서 있는 프레임 수:", [len(i) for i in stills], "/ 정지 구간 길이:", [e - s for s, e in stops])
    os.makedirs(TABLE_DIR, exist_ok=True)
    df.to_csv(f"{TABLE_DIR}/figure3_smoothing.csv", index=False, encoding="utf-8-sig")

    sm, sp = kept[CHOSEN]
    out = target.copy()                                # 제공 후처리 결과에, 스무딩한 이동량을 더함
    out[:, :, 2] += sm[:, 0][:, None]
    out[:, :, 0] += sm[:, 1][:, None]
    np.save(f"{PROCESSED_DIR}/{NAME}_smooth.npy", out)
    save_plot(np.arange(len(sp)) / fps, kept[0.0][1], sp, stops, fps, df)

    # 새로 찍은 클립에도 같은 강도(CHOSEN)로 적용: 이동량만 스무딩하고 자세는 그대로 둔다 (같은 카메라라 fps 도 같음)
    for path in sorted(glob(f"{PROCESSED_DIR}/*_traj.npy")):
        name = os.path.basename(path)[:-9]                 # "{name}_traj.npy" 에서 이름만
        if name in CLIPS + OTHER_SETUP:
            continue
        clip, base = np.load(path), np.load(f"{PROCESSED_DIR}/{name}_target.npy")
        move = (clip - base)[:, 0][:, [2, 0]]              # p1_3 이 더한 이동량: [앞뒤, 좌우] (m)
        move = np.stack([ema(move[:, 0], CHOSEN, fps), ema(move[:, 1], CHOSEN, fps)], 1)
        base[:, :, 2] += move[:, 0][:, None]
        base[:, :, 0] += move[:, 1][:, None]
        np.save(f"{PROCESSED_DIR}/{name}_smooth.npy", base)
        print(f"{name}: 같은 강도({CHOSEN}초)로 스무딩 → {name}_smooth.npy")


if __name__ == "__main__":
    main()