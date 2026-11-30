# Go2_follow_AI_MachineLearning

사람과 동행하는 4족 로봇(Go2)을 위한 보행자 거리 · 동작 분류
(중앙대학교 AI & Machine Learning 기말 프로젝트. 현재는 과제 단계인 "3D Motion Data Post-Processing"까지 진행)

## 무엇을 하려는가

Go2가 사람 뒤를 따라가려면, 로봇 눈높이(약 35 cm) 카메라로 앞사람이 **얼마나 떨어져 있고 어떻게 움직이는지** 알아야 한다.

- 목표: 앞사람의 거리와 동작(직진, 좌회전, 우회전, 멈춤, 돌아섬)을 분류해 사람을 따라 동행하는 것
- 이번 학기 범위: 한 사람(본인), 실내 복도, 35 cm 높이 광각 카메라
- 분류 계획(기말): 1단계 거리(가깝다 / 멀다) → 2단계 동작

지금까지는 분류에 넣을 입력을 만드는 단계다. 영상에서 3D 관절을 뽑고, 관절 좌표에 없는 "사람의 위치"를 되살린다.

## 파이프라인

| 단계 | 스크립트 | 하는 일 |
|---|---|---|
| 추출 | `scripts/p1_create_raw_keypoints.py` | 영상에서 MediaPipe Pose로 관절 33개 추출 |
| ① 지면 정렬 | `scripts/p1_2_post_processing.py` | 가장 낮은 발을 높이 0에 맞춤 (수업 제공) |
| ② 궤적 재생성 | `scripts/p1_3_trajectory.py` | 화면 속 몸통 크기로 거리와 좌우 위치를 복원해 관절 33개에 더함 |
| ③ Smoothing | `scripts/p1_4_smoothing.py` | 복원한 이동량에 과거 프레임만 쓰는 지수 이동 평균 적용 |
| 시각화 | `scripts/viz_viser_compare.py`, `scripts/viz_mujoco_follow.py` | 처리 전후 비교(Viser), Go2가 따라가는 장면(MuJoCo) |

`scripts/f1_viewpoint.py`는 촬영 조건(카메라 높이, 렌즈)별 추출 품질을 비교한다.
`p2_create_dataset.py`, `p3_train_mlp.py`, `p4_predict.py`는 수업 제공 분류 코드이며 기말에서 사용한다.

## 설치

```bash
git clone https://github.com/rhslxkd/Go2_follow_AI-MachineLearning.git
cd Go2_follow_AI-MachineLearning
conda env create -f environment.yml
conda activate ai_ml_final
pip install mujoco robot_descriptions    # MuJoCo 시각화에만 필요
```

**확인한 환경**
- Ubuntu 22.04 LTS (Windows WSL2)
- macOS (Apple Silicon)

Windows 네이티브 환경에서는 아직 확인하지 않았다.

Go2 모델은 `viz_mujoco_follow.py`를 처음 실행할 때 공개 저장소(mujoco_menagerie)에서 자동으로 받는다.

## 실행 순서

```bash
python scripts/p1_create_raw_keypoints.py     # data/raw_videos/*.MOV → data/raw_keypoints/*.npz
python scripts/p1_2_post_processing.py        # → data/processed/*_target.npy (끝나면 Viser가 뜬다. Ctrl+C로 종료)
python scripts/p1_3_trajectory.py             # → data/processed/*_traj.npy, results/tables/figure2.csv
python scripts/p1_4_smoothing.py              # → data/processed/*_smooth.npy, results/tables/figure3_smoothing.csv
python scripts/f1_viewpoint.py                # → results/tables/figure1.csv

python scripts/viz_viser_compare.py h_35_wide_target h_35_wide_traj   # 처리 전후를 겹쳐서 재생
python scripts/viz_mujoco_follow.py right_1_smooth                    # → results/videos/right_1_smooth_follow.mp4
```

`data/processed/`는 저장소에 올리지 않는다. 위 순서로 다시 만들 수 있다.

## 데이터와 결과

- `data/raw_videos/`: 직접 촬영한 영상 (본인만 등장). `h_*`는 촬영 조건 비교용, `*_1`은 동작별 클립
- `data/raw_keypoints/`: 추출한 관절 좌표
- `results/tables/`, `results/figures/`, `results/videos/`: 실험 표, 그래프, MuJoCo 영상

돌아섬(`turnback_1`): 사람이 3 m 부근에서 돌아오면 Go2가 뒤로 물러난다. Go2는 "사람과 1 m 유지" 규칙으로 움직인다.

![turnback_1](results/videos/turnback_1_smooth_follow.gif)

## 출처

- 수업 제공 코드: `p1_create_raw_keypoints.py`(촬영 조건에 맞게 수정), `p1_2_post_processing.py`, `p2_create_dataset.py`, `p3_train_mlp.py`, `p4_predict.py`, `utils/viser_test.py`
- [MediaPipe Pose](https://developers.google.com/mediapipe), [Viser](https://github.com/nerfstudio-project/viser), [MuJoCo](https://mujoco.org), Go2 모델: [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)
