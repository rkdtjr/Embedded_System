# 공개 데이터 자동 벤치마크

## 작업 중 손 추적 비교

`data/hint/partial.zip`의 VAL 이미지를 사용한다. 다음 명령으로 두 상황을 함께 평가한다.

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m benchmarks.task_pair
```

결과는 `results/grip_partial/index.html`, `summary.json`, `scores.json`에 저장된다. 재추론 없이 표와 HTML만 만들려면 `.venv/bin/python -m benchmarks.task_report`를 실행한다. 새 192px 정렬 SimCC 모델은 `--models MP Hybrid 경로.onnx --out results/새실험`으로 비교한다.

- 물체를 쥔 손은 검증 사진에서 사전에 육안으로 선정한 `hint_grips.txt` 40건이다. 필기구와 식기 등을 포함하며 펜 전용 점수로 해석할 수 없다. 각 사진에서 정답 손 주변을 16대 9로 잘라 첫 추적 출력을 채점한다. 모델이 다른 손을 선택해도 정답 손으로 교체하지 않는다.
- 부분 손은 다른 영상 출처에서 시드 42로 고른 40건이다. 정답이 21개 모두 있는 사진을 12프레임 동안 확대하고 최종 구도를 6프레임 더 유지한다. 손목 없이 한 손가락 또는 두 손가락의 관절만 남은 마지막 프레임을 각각 20건 채점한다. 실제 원근 변화나 손동작은 재현하지 않는다.
- 모든 모델은 640×360 입력과 검출 기준 0.30을 사용한다. MP와 Hybrid는 실행 코드의 PostProcessor를, A0·A2는 회전 보정과 기존 관절 필터를 사용한다. 사례마다 필터를 초기화하고 15Hz로 시간을 모사한다. 카메라 지연과 서보 제어는 제외한다.
- 관절 F1은 정답과 화면에 표시한 관절 수의 합으로 일치 수의 두 배를 나눈 뒤 사례별로 평균한다. 동일 번호이고 거리가 투영된 손 긴 변과 화면 높이 중 작은 값의 10% 이내면 일치한다. 가려져도 좌표가 있는 관절은 포함하며 미라벨 관절은 양쪽에서 제외한다. 출력이 없거나 이전 추적값을 유지한 경우 0점이다.

## 기존 자세·크롭 회귀 평가

프로젝트 루트에서 실행한다. 카메라 연결, 사용자 촬영, 수동 라벨 작업은 필요 없다. 현재 로컬에 hand-keypoints의 `data/datasets`와 FreiHAND의 `data/frei_eval/val_rgb.zip`이 준비되어 있다. 서버의 원본 ZIP과 투영 라벨로 검증 묶음을 다시 만들 때만 `python -m benchmarks.pack_frei_eval`을 쓴다.

```bash
.venv/bin/python -m benchmarks.public_pose --out results/public_base.json
```

다른 모델은 `--model 경로.onnx`와 별도 `--out`을 지정한다. 동일한 검출기, 시드, 표본 수로 비교한다. 기본값은 seed 42, 자세군당 40장, 배경 비교 120묶음이다. 기본 평가에는 사용자가 직접 측정해야 하는 PiCam·웹캠 성능과 영상 추적 안정성을 포함하지 않는다.

| 평가 | 표본과 조건 |
|---|---|
| 근접 확대 | 세 자세군 모두에서 원본 너비와 높이의 55%, 40%, 25% 영역을 손끝 부근에서 추출 |
| 가장자리 잘림 | 손 상자 한 변의 20%, 35%, 50%, 65%를 잘라냄 |
| 자세 조합 | hand-keypoints val에서 네 손가락 펴짐, 접힘, 혼합을 동수 추출. 손목에서 손끝까지의 거리와 PIP까지 거리 비율이 1.1 초과면 펴짐, 0.9 미만이면 접힘. 엄지·교차·회전까지 설명하는 복잡도 지표는 아님 |
| 배경 | FreiHAND 검증 인덱스 31000–32559에서 같은 손의 세트 0·1·2·3을 비교. 0은 진단용이고 새 모델 학습에는 제외. 배경 합성과 색상 보정이 함께 달라짐 |

YOLO 최고 점수 손 하나에 SimCC를 적용한다. 미검출은 해당 관절 모두 오답이다. 출력 JSON의 joints는 프레임 안의 라벨 관절, tips는 그중 다섯 손끝, outside는 잘림으로 화면 밖으로 나간 관절이다. 각 n은 평가에 사용한 관절 수다. pck 배열은 **원본 손 상자의 긴 변** 대비 오차 5%, 10%, 15% 이내인 비율이다. 분모가 0이면 null이다. FreiHAND의 프레임 안 좌표에는 가려진 점도 포함된다. 기존 crop_benchmark의 대각선 기준 두 손끝 동시 적중률과 직접 비교하지 않는다.

자세와 배경 평가에는 같은 입력에 정답 손 상자를 넣은 `gt_box/...` 결과도 기록한다. 이 경우 검출을 건너뛰며, 일반 결과와의 차이에는 미검출과 상자 위치 오차가 모두 반영된다. 일반 결과의 `with_prediction`은 예측이 한 개 이상 나온 프레임 수다. 정답 상자와의 일치 여부는 따로 판정하지 않는다.

두 데이터셋 모두 개발용 검증 자료이므로 독립적인 실제 카메라 성능으로 해석하지 않는다. 테스트용 소규모 실행은 `--count 10 --pairs 30`으로 재현한다.

## 회전 정렬 및 좌표 회귀 비교

서버에서는 독립 경로 `runs/simcc_pose/aligned_1212`에 학습 스크립트와 패키지 복사본을 두고 `training/run_aligned.sh`로 실행했다. 로컬의 `benchmarks/run_aligned.sh`는 학습이 끝난 모델을 가져와 두 평가를 실행한다. `python -m benchmarks.aligned_report`로 [표](../results/aligned/comparison.md)를 갱신할 수 있다.

| 실험 | 손 방향 | 모델 출력 |
|---|---|---|
| A | 원본 | 배경 세트 1·2·3으로 학습한 SimCC |
| MP | 공식 HandLandmarker | IMAGE 모드, 프레임별 검출 |
| B | 정렬 | SimCC |
| C | 정렬 | 전역 평균 풀링과 선형 XY 회귀 |
| D | 정렬 | 전역 평균 풀링과 선형 XYZ 회귀 |

정렬 모델은 `--align`으로 실행한다. 손목에서 중지 MCP를 향하는 벡터가 위를 향하도록 돌린 후 학습에는 기존 ±45도 각도 증강을 적용한다. 검출 파이프라인에서는 YOLO가 예측한 벡터를 쓴다. 정답 영역 평가에서는 정답 벡터를 사용한다. C와 D는 일반 L1 좌표 손실을 사용하며 세 모델 모두 기존 화면 밖 거리 감쇠와 가시성 BCE를 유지한다. 손끝 추가 가중치는 없다. D의 상대 깊이는 손목과의 깊이 차이에 카메라 초점거리를 곱한 후 손목 깊이 및 크롭 크기로 나눈 근사값이다. 3D가 없는 표본은 Z 손실에서 제외한다.

[HInt](https://github.com/ddshan/hint)의 부분 배포 ZIP을 `data/hint/partial.zip`에 두고 크기와 CRC를 확인한 후 `data/hint/verified` 표시 파일을 만든다. 학습이나 에폭 선택에 HInt를 넣지 않는다. 모델 구조 비교용 VAL은 각 출처에서 고정 시드 42로 300개 파일씩 추출한다. 무효 주석 제외 후 New Days 299개, EPIC 300개다. TEST는 따로 보관한다.

```bash
.venv/bin/python -m benchmarks.hint_pose --model runs/mnv4_sets123_60/best_simcc_192.onnx --out results/aligned/A_hint.json
.venv/bin/python -m benchmarks.hint_pose --model data/models/hand_landmarker.task --out results/aligned/MP_hint.json
```

전체 프레임 평가는 여러 손 중 정답 상자와 IoU가 가장 높은 후보를 매칭하고 0.3 미만이면 미검출로 집계한다. MP는 최대 2개 손으로 설정했다. `gt_region`은 손목과 중지 MCP 라벨이 있는 손만 사용한다. MP의 영역 진단은 검출 과정도 포함하므로 다른 모델의 관절 단독 점수와 직접 비교하지 않는다. `occluded`는 HInt의 가림 표시를 사용하며 물체 가림과 자기 가림을 구분하지 않는다. 기존 공개 평가와 같은 PCK 분모를 사용하며 공식 HInt 리더보드 수치와는 차이가 있다.

데이터 확장용 `benchmarks/select_pose.py`는 A–D의 HInt VAL 전체 프레임 손끝 PCK@0.05를 두 출처에 동일 가중치로 평균한다. 이 순위는 자동 배포에 쓰지 않는다. E는 기존 표본 중 20%를 InterHand로 교체한다. F는 기존 60%, InterHand 20%, AnyHand 20%로 구성한다. 에폭당 샘플 수·학습 스텝을 고정하고 각 모델을 ImageNet 초기값에서 독립적으로 학습한다. 20%는 실험을 위한 설정이다. 표본이 부족한 출처는 복원 추출한다.
