# Go2_follow_AI_MachineLearning

> 따라가는 4족 로봇(Go2)을 위한 사람의 다음 보행 상태 예측: Go2 눈높이 영상 기반
> (AI & Machine Learning 기말 프로젝트, Assignment 02 포함)

## 1. 개요
<!-- TODO: 한 줄 소개, 시나리오 그림 (사람이 앞, Go2가 뒤, 카메라 40 cm) -->

## 2. 클래스
| 클래스 | 라벨 규칙 | 로봇 반응 |
|---|---|---|
| 직진 | | |
| 멈춤 | | |
| 좌로 전환 | | |
| 우로 전환 | | |
| 머뭇거림 | | |
| 돌아섬 | | |

## 3. 파이프라인
<!-- TODO: 영상 → 추출 → 후처리 → 시각화 (→ 기말: 분류) -->

## 4. 설치
<!-- TODO -->

## 5. 실행 순서 (재현)
<!-- TODO: 스크립트 실행 순서와 입출력 경로 -->

## 6. 데이터
- 원본 영상은 공개하지 않는다 (참가자 얼굴 포함). 추출한 키포인트만 공개한다.
- `data/labels/clips.csv`: 클립별 클래스, 카메라 높이, 동작 구간(시작·끝 프레임), 사람, 장소
<!-- TODO: 촬영 조건 -->

## 7. 제공 코드 vs 수정
| 파일 | 출처 | 수정 내용 | 이유 |
|---|---|---|---|
| scripts/p1_create_raw_keypoints.py | 수업 제공 | | |
| scripts/p1_2_post_processing.py | 수업 제공 | | |
| scripts/p2_create_dataset.py | 수업 제공 | | |
| scripts/p3_train_mlp.py | 수업 제공 | | |
| scripts/p4_predict.py | 수업 제공 | | |
| utils/viser_test.py | 수업 제공 | | |

## 8. 실험과 결과
<!-- TODO: E1 시점(40 vs 150 cm), 궤적 복원, smoothing, MuJoCo 추종 -->

## 9. 한계
<!-- TODO -->

## 10. 출처
<!-- TODO: 수업 제공 코드, MediaPipe, MuJoCo, Go2 모델 -->
