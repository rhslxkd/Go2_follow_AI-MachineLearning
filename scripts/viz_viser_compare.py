# scripts/viz_viser_compare.py
# 시각화: 처리 전(주황)과 처리 후(초록) 관절 33개를 같은 Viser 화면에 겹쳐서 재생한다. 제공된 PoseViser 를 그대로 쓴다.
#   사용: python scripts/viz_viser_compare.py h_35_wide_target h_35_wide_traj     (실험 2: 궤적 재생성 전 / 후)
#         python scripts/viz_viser_compare.py h_35_wide_traj h_35_wide_smooth     (실험 3: Smoothing 전 / 후)
#   입력: data/processed/{이름}.npy  (T, 33, 3), 좌표 [x 오른쪽, y 위, z 앞]
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

BEFORE = sys.argv[1] if len(sys.argv) > 1 else "h_35_wide_target"
AFTER = sys.argv[2] if len(sys.argv) > 2 else "h_35_wide_traj"


def main():
    before = np.load(f"{ROOT}/data/processed/{BEFORE}.npy")
    after = np.load(f"{ROOT}/data/processed/{AFTER}.npy")
    vis = PoseViser(grid_size=5.0, grid_spacing=1.0, fps=30)   # 바닥 격자 한 칸 = 1 m, 촬영과 같은 30 fps
    vis.server.scene.set_up_direction("+y")                    # 데이터는 y 가 위쪽
    vis.pose_points.visible = False                            # 한 명짜리 재생용 점이 원점에 남아 있어서 숨김
    vis.play_two_sequences(before, after, offset=0.0)          # offset 0 = 같은 자리에 겹쳐 그림


if __name__ == "__main__":
    main()
