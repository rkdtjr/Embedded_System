# 책상 위 Pi 카메라와 웹캠용 손 자세 학습

기존 YOLO 검출기와 SimCC 추론 구조는 유지한다. 한 프레임에 손 하나를 담고, 검출기가 놓친 프레임도 같은 간격으로 저장한다. MediaPipe는 훈련 자료의 좌표 초안을 만들 때만 사용한다. 원본은 로컬에 보관하고, 책상 위 개인정보와 불필요한 얼굴이 촬영 범위에 들어오지 않도록 구도를 잡는다.

## 1. 카메라별 수집

프로젝트 루트에서 실행한다. Pi의 촬영 환경은 NumPy, OpenCV, Picamera2와 프로젝트의 `src` 경로만 있으면 된다. 데스크톱 예시는 현재 프로젝트 가상환경을 활성화한 상태를 가정한다. 미리보기와 검수는 창을 표시할 수 있는 OpenCV가 필요하다. headless 전용 빌드는 피한다. 미세조정은 PyTorch, timm, ONNX, tqdm을 사용하고 평가는 ultralytics, ncnn, onnxruntime도 사용한다.

```bash
# Pi에서 실행
PYTHONPATH=src python3 -m training.real_pose capture desk-train-01 --camera picam --split train
# 웹캠이 연결된 데스크톱에서 실행
python -m training.real_pose capture web-train-01 --camera webcam --split train --preview
```

- 기본값은 640×480, 동작당 준비 3초 후 1초 간격 8장, 세션당 총 64장이다. 터미널에 다음 동작이 표시된다. 프롬프트마다 손이 계속 다른 모양이 되도록 천천히 움직인다. `--preview`에서 Q로 조기 종료할 수 있다. 미리보기와 안내 문구는 저장되지 않는다.
- 두 카메라 모두 같은 동작을 수행한다. Pi는 실제 작업면 위에서 손등, 물체에 의한 가림, 화면 가장자리를 담는다. 웹캠은 정면과 비스듬한 각도, 앞뒤 거리 변화를 담는다. 조명과 배경이 바뀔 때마다 기본 자세와 복잡한 자세를 모두 포함한다.
- 시작안은 카메라당 train 4회, val 1회, test 1회다. 검수 전 최대 768장이다. 매번 새 세션 ID를 준다. 예를 들어 `desk-val-01 --camera picam --split val`을 쓴다. 동일 동작을 동시 촬영한 두 카메라와 같은 영상에서 잘라낸 클립은 반드시 같은 split에 둔다. val과 test는 다른 촬영 회차, 가능하면 다른 날짜와 사람으로 분리한다.
- Pi의 `data/real_sessions/<세션>` 폴더 전체를 로컬의 같은 경로에 모은다. 이미 찍은 단일 동작 영상은 아래와 같이 가져온다. 같은 파일을 여러 split에 넣거나 동일한 승인 이미지를 중복 사용하면 export가 중단된다. 재인코딩이나 연속 프레임은 자동 판별하지 못한다.

```bash
python -m training.real_pose capture desk-cross-02 --camera picam --split train \
  --video desk-cross.mp4 --pose cross --stride 15 --count 12
```

| 동작 | 촬영할 변화 |
|---|---|
| mixed | 각 손가락의 굽힘을 다르게 조절하고 조합을 바꾸기 |
| cross | 손가락끼리 교차한 뒤 각도 변화로 겹침을 바꾸기 |
| opposition | 엄지로 다른 네 손가락의 끝과 중간에 차례로 닿기 |
| curl | 손을 말고 펴는 중간 자세를 천천히 만들기 |
| tilt | 굽힌 손을 손날, 손등, 손바닥 방향으로 회전하기 |
| tool | 펜을 쥐고 쓰기, 작은 물건을 집고 놓기 |
| edge | 복잡한 상태에서 카메라 가까이 또는 가장자리로 이동하기 |
| control | 편 손과 주먹을 번갈아 만들기 |

## 2. 관절 검수와 내보내기

```bash
python -m training.real_pose review desk-train-01
python -m training.real_pose review web-train-01
# 나머지 세션도 동일하게 검수한 뒤 새 디렉터리에 내보낸다.
python -m training.real_pose export --out data/real_pose
```

훈련 세션에서만 `data/models/hand_landmarker.task`로 초벌 좌표를 생성한다. 초벌 생성 실패, `--manual`, 검증·시험 세션은 빈 화면 위에 직접 표시한다. 검출이 어렵다는 이유로 제외하면 성능이 부풀려진다. 촬영 실패나 안내와 다른 동작은 S로 제외한다.

손목 0, 엄지 1–4, 검지 5–8, 중지 9–12, 약지 13–16, 소지 17–20 순으로 손바닥 쪽부터 끝까지 표시한다. 각 손가락 끝, 서로 교차하는 관절, 물체에 가려진 관절을 특히 확인한다.

- 좌클릭으로 현재 점을 놓고 다음으로 이동한다. 우클릭은 가까운 점 선택, A/D는 이전과 다음 점이다.
- X는 좌표 미상(0)이다. 화면 밖이거나 위치를 판단하기 어려우면 쓴다. 위치는 알지만 가려진 점은 놓은 후 다시 선택해 O로 가림(1)과 보임(2)을 전환한다. 가림 좌표도 좌표 손실에 들어간다.
- R로 초기화하고 Enter로 승인한다. 최소 6개 좌표와 보이는 점 1개가 필요하다. 빠진 점은 미상으로 저장되므로 21개를 모두 점검한다. Q로 중단했다가 재실행하면 미검수 프레임부터 이어진다.
- 승인된 라벨만 복사한다. 상자는 알려진 관절의 범위에 12% 여백을 더해 생성한다. 심한 잘림에서는 작은 상자가 생길 수 있다. 내보낸 디렉터리는 덮어쓰지 않는다.

## 3. 미세조정 및 비교

```bash
python -m training.train_simcc_pose --data-dir data/real_pose \
  --init data/models/simcc_mnv4_conv_m_192.pt --freeze-bn \
  --epochs 3 --batch-size 16 --lr 0.00005 --workers 2 --out-dir runs/desk-v1

python -m benchmarks.real_pose --split val --model data/models/simcc_mnv4_conv_m_192.onnx \
  --out results/desk-val-base.json
python -m benchmarks.real_pose --split val --model runs/desk-v1/best_simcc_192.onnx \
  --out results/desk-val-v1.json
```

소량의 데이터에서 시작할 실험 설정이다. `--init`은 체크포인트의 구조와 가중치를 불러온다. `--freeze-bn`은 BatchNorm의 이동 통계만 고정한다. 기존 데이터에서의 퇴행이 크면 별도 출력 폴더로 `--replay-dir data/datasets_amodal`을 추가해 기존 훈련 표본을 같은 수만큼 섞은 대조 실험을 한다. 실촬영 세션이 replay 원본과 중복되지 않게 한다.

훈련 중 best는 정답 크롭에서 보이는 관절의 PCK@0.08로 고른 후보이며 기존 모델을 자동으로 교체하지 않는다. 외부 평가에서는 화면상 정답 상자의 긴 변 5% 이내를 적중으로 센다. `gt_crop`은 정답 상자, `pipeline`은 YOLO 최고 점수 상자부터 시작하며 검출 실패도 오답이다. `detections`는 후보가 나온 프레임 수다. 보이는 전체 관절과 다섯 손끝의 적중률을 카메라·동작별로 비교한다. 가려진 관절과 시간축 흔들림은 이 평가로 확인할 수 없다.

val에서 두 카메라의 비전형 동작별 결과와 control 퇴행을 함께 확인한다. 후보 선택이 끝나면 두 평가 명령에서 `--split test`와 별도 결과 파일을 사용해 한 번 더 비교한다. 실제 장비별 결과가 좋아질 때만 배포한다.

## 4. 로컬 예비 실험

실제 카메라에 접근할 수 없는 환경에서 학습과 평가 경로를 검증했다. 기존 hand-keypoints의 단일 손 라벨에서 엄지를 제외하고 손목에서 각 손끝까지의 거리를 손목에서 PIP까지의 거리로 나눴다. 1.1 초과와 0.9 미만인 손가락이 공존하면 혼합, 네 손가락 모두 1.1 초과면 펴짐, 모두 0.9 미만이면 접힘으로 분류했다. 2D 근사치라 교차, 가림, 엄지 동작, 실제 관절 각도를 모두 반영하지는 않는다.

기본 train에서 미세조정용 480장(혼합 288, 펴짐 96, 접힘 96)과 후보 선택용 96장을 분리했다. 기본 val에서 비교용 240장을 뽑았다. 총 816장의 파일 해시는 모두 달랐다. 기존 모델이 이미 원 데이터의 train으로 학습하고 val로 평가된 이력이 있으므로 독립적인 실환경 시험 결과로 해석하지 않는다.

| YOLO + SimCC 손끝 PCK@0.05 | 원본 | 일반 미세조정 | BN 통계 고정 |
|---|---:|---:|---:|
| 펴짐 60장 | 86.91% | 86.58% | 86.58% |
| 접힘 60장 | 75.33% | 58.33% | 74.33% |
| 혼합 120장 | 69.00% | 58.50% | 68.00% |
| 전체 240장 | 75.04% | 65.44% | 74.21% |

혼합 자세에서 원본의 정답 상자 손끝 PCK는 70.33%였다. 검출 상자를 바꿔도 격차가 남았다. 두 후보 모두 3회 학습 중 첫 번째 epoch가 선택됐다. 작은 표본의 단일 실행이며 BN 고정 실험에는 학습 전 검증이 추가되어 배치 순서가 달라질 수 있다. 기존 표본의 비중만 바꿔서는 이 실험에서 개선되지 않았다. 두 후보를 배포하지 않았다.

재현용 명령은 다음과 같다. 이미 생성된 `data/pose_pilot`은 그대로 사용한다. 새로 만들 때만 첫 명령을 실행한다.

```bash
python -m benchmarks.pose_pilot
python -m training.train_simcc_pose --data-dir data/pose_pilot --init data/models/simcc_mnv4_conv_m_192.pt \
  --epochs 3 --batch-size 16 --lr 0.00005 --workers 0 --out-dir runs/pose_pilot
python -m training.train_simcc_pose --data-dir data/pose_pilot --init data/models/simcc_mnv4_conv_m_192.pt \
  --epochs 3 --batch-size 16 --lr 0.00005 --workers 0 --out-dir runs/pose_frozen --freeze-bn
python -m benchmarks.real_pose --data-dir data/pose_pilot --model data/models/simcc_mnv4_conv_m_192.onnx --out results/pilot_before.json
python -m benchmarks.real_pose --data-dir data/pose_pilot --model runs/pose_pilot/best_simcc_192.onnx --out results/pilot_after.json
python -m benchmarks.real_pose --data-dir data/pose_pilot --model runs/pose_frozen/best_simcc_192.onnx --out results/pilot_frozen.json
```

## 5. FreiHAND 배경 합성본 실험

공식 ZIP의 training/rgb에서 인덱스 i, i+32560, i+65120, i+97680은 같은 관절 투영을 공유한다. 아래 스크립트는 원본 32,560개를 기존 좌표와 비교하고 4개 버전에 대해 YOLO 21점 라벨을 생성한다. all_labels의 freihand_00000042.txt는 ZIP 내 training/rgb/00000042.jpg에 대응한다. 화면 내 좌표는 2, 화면 밖은 0이다. 실제로 가려졌는지는 이 투영으로 판별하지 않는다.

원본 인덱스 0–30999에서 합성본을 한 장씩 선택하고 hand-keypoints 학습분을 함께 사용한다. 31000–32559는 기존 검증 분할을 유지한다. 이 분할은 인물 단위 독립성을 보장하지 않는다. 추가 검증은 정답 크롭에서 동일 자세의 그린스크린과 합성본을 비교한다. 사람의 수동 검수를 거친 실촬영 검증과 구분한다.

```bash
D=runs/pose_audit_1212
python -m training.freihand_variants "$D/data"
python -m training.train_simcc_pose --data-dir "$D/data" --init runs/simcc_pose/mnv4_conv_m_192/best.pt \
  --freeze-bn --epochs 1 --lr 0.00002 --batch-size 96 --workers 6 --device cuda --out-dir "$D/model"
python -m benchmarks.freihand_pairs "$D/data" runs/simcc_pose/mnv4_conv_m_192/best.pt "$D/model/best.pt"
```

## 6. 매 epoch마다 합성본을 바꾸는 60 epoch 실험

서버 실험 경로는 `runs/simcc_pose/mnv4_sets123_60`이다. 이 실험의 rgb 폴더에는 공식 ZIP의 training/rgb/00032560.jpg부터 00130239.jpg까지 파일명 그대로 둔다. 기존 datasets_amodal에 있는 FreiHAND 라벨의 원래 인덱스를 사용하고, 이미지는 학습 때마다 세트 1·2·3 중 하나로 교체한다. 검증용 버전은 시드 42로 고정한다. 기존 검증 PCK와 달리 base와 composite PCK의 산술평균으로 최적 체크포인트를 고른다.

```bash
D=runs/simcc_pose/mnv4_sets123_60
python -m training.train_simcc_pose --data-dir data/datasets_amodal --composite-rgb "$D/rgb" \
  --backbone mobilenetv4_conv_medium.e500_r256_in1k --img-size 192 --num-bins 384 \
  --epochs 60 --batch-size 128 --lr 1e-3 --workers 8 --device cuda --out-dir "$D/model"
```
