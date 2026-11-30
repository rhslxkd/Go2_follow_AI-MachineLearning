import os
import sys
import numpy as np
import mujoco
import imageio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = sys.argv[1] if len(sys.argv) > 1 else "h_35_wide_traj"
FPS = 30.0            # 촬영 fps
START_LINE = 1.0      # p1_3 과 같음: 궤적의 0 은 카메라에서 1 m
HEAD = 0.29           # Go2 몸통 중심 → 머리 (m). 시작할 때 Go2 머리를 카메라 자리에 둔다
BASE_Z = 0.27         # 서 있는 Go2 의 몸통 높이 (모델의 home 자세)
FOLLOW = 1.0          # 유지하려는 거리 (m): 영상 시작 때 사람~카메라 거리
GAIN = 2.0            # 거리 오차 1 m 당 속도 (m/s)
V_MAX, W_MAX = 1.2, 1.5   # 최대 속도 (m/s), 최대 회전 속도 (rad/s)
CADENCE = 2.0         # 걸음 수 (Hz)
LEGS = {"FL": 0.0, "RR": 0.0, "FR": np.pi, "RL": np.pi}   # 트롯: 대각선 다리끼리 같이 움직임
BONES = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),          # 얼굴
         (11, 12), (11, 23), (12, 24), (23, 24),                                                # 몸통
         (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),                            # 왼팔·손
         (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),                            # 오른팔·손
         (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),                                      # 왼다리·발
         (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)]                                      # 오른다리·발
ORANGE, WHITE = np.array([1.0, 0.55, 0.1, 1.0], np.float32), np.array([0.95, 0.95, 0.95, 1.0], np.float32)


def follow(hip_xy):
    """따라가기 규칙으로 Go2 몸통의 (x, y, 방향, 속도)를 프레임마다 계산"""
    dt = 1.0 / FPS
    pos, yaw, out = np.array([-HEAD, 0.0]), 0.0, []
    for target in hip_xy:
        heading = np.array([np.cos(yaw), np.sin(yaw)])
        d = target - (pos + HEAD * heading)                  # 머리 → 사람
        dist = np.linalg.norm(d)
        v = float(np.clip(GAIN * (dist - FOLLOW), -V_MAX, V_MAX))   # 사람이 다가오면(거리 < FOLLOW) 뒤로 물러난다
        err = (np.arctan2(d[1], d[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
        yaw += float(np.clip(err, -W_MAX * dt, W_MAX * dt))
        pos = pos + v * dt * heading
        out.append([pos[0], pos[1], yaw, v])
    return np.array(out)


def sphere(scn, pos, radius, rgba):
    g = scn.geoms[scn.ngeom]; scn.ngeom += 1
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]), np.asarray(pos, float), np.eye(3).flatten(), rgba)


def capsule(scn, p1, p2, radius, rgba):
    g = scn.geoms[scn.ngeom]; scn.ngeom += 1
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), rgba)
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    if hasattr(mujoco, "mjv_connector"):
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, p1, p2)
    else:                                                    # 옛 MuJoCo(3.1 이전)에서는 함수 이름이 다르다
        mujoco.mjv_makeConnector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, *p1, *p2)


def draw_human(scn, P):
    for i, j in BONES:
        capsule(scn, P[i], P[j], 0.012 if i <= 10 else 0.025, ORANGE)
    for i in range(33):
        sphere(scn, P[i], 0.018 if i <= 10 else 0.035, WHITE)                  # 관절 33개 전부
    capsule(scn, (P[11] + P[12]) / 2, (P[9] + P[10]) / 2, 0.012, ORANGE)      # 목: 관절이 아니라 보기 편하라고 그은 선


def main():
    from robot_descriptions import go2_mj_description
    model = mujoco.MjModel.from_xml_path(os.path.join(os.path.dirname(go2_mj_description.MJCF_PATH), "scene.xml"))
    model.vis.global_.offwidth, model.vis.global_.offheight = 640, 480
    data = mujoco.MjData(model)
    adr = {leg: [model.joint(f"{leg}_{part}_joint").qposadr[0] for part in ("hip", "thigh", "calf")] for leg in LEGS}

    traj = np.load(f"{ROOT}/data/processed/{NAME}.npy")                       # (T, 33, 3)
    human = np.stack([START_LINE + traj[..., 2], -traj[..., 0], traj[..., 1]], -1)   # MuJoCo 좌표 [앞, 왼쪽, 위], 원점 = 카메라
    hip = human[:, [23, 24]].mean(1)
    go2 = follow(hip[:, :2])

    r_side = mujoco.Renderer(model, 480, 640)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    os.makedirs(f"{ROOT}/results/videos", exist_ok=True)
    out = f"{ROOT}/results/videos/{NAME}_follow.mp4"
    writer = imageio.get_writer(out, fps=int(FPS), macro_block_size=1)
    phase, dist = 0.0, []
    for k, (x, y, yaw, v) in enumerate(go2):
        stride = min(abs(v) / 0.3, 1.0)                                       # 느리면 보폭을 줄이고, 멈추면 선 자세
        phase += 2 * np.pi * CADENCE / FPS * (stride > 0.05)
        data.qpos[:3] = [x, y, BASE_Z]
        data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        for leg, offset in LEGS.items():
            p = phase + offset
            data.qpos[adr[leg]] = [0.0, 0.9 - 0.25 * stride * np.sin(p), -1.8 - 0.35 * stride * max(0.0, np.cos(p))]
        mujoco.mj_forward(model, data)
        head = np.array([x, y]) + HEAD * np.array([np.cos(yaw), np.sin(yaw)])
        dist.append(np.linalg.norm(hip[k, :2] - head))

        cam.lookat[:] = [(x + hip[k, 0]) / 2, (y + hip[k, 1]) / 2, 0.6]; cam.distance, cam.azimuth, cam.elevation = 5.0, 115.0, -12.0
        r_side.update_scene(data, cam); draw_human(r_side.scene, human[k])
        writer.append_data(r_side.render())
    writer.close()
    dist = np.array(dist)
    print(f"saved {out} ({len(dist)} frames)")
    print(f"사람 이동 {hip[-1, 0] - hip[0, 0]:.2f} m, Go2 이동 {go2[-1, 0] - go2[0, 0]:.2f} m")
    print(f"사람(엉덩이)–Go2(머리) 거리: 평균 {dist.mean():.2f} m, 최소 {dist.min():.2f} m, 최대 {dist.max():.2f} m")


if __name__ == "__main__":
    main()
