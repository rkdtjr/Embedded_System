# 관절 Attention과 손목 기준 3D 학습

기존 192px MobileNetV4 Medium과 FPN에 관절별 48×48 특징 맵 임베딩, 128차원 4헤드 Attention 한 층을 붙인다. X와 Y는 기존 SimCC 384구간으로 출력한다. 나머지 출력은 화면 내 관절 여부를 나타내는 로짓, 손목 기준 3차원 벡터(m), 크롭 한 변에 대한 상대 Z다. 카메라에서 손까지의 절대 거리는 포함하지 않는다.

## 실행

서버의 `~/shadowless_light`에서 아래 환경을 쓴다. 이미지 경로는 이 디렉터리 기준이다. 새 디렉터리에서 재현할 때는 D를 해당 코드 사본으로 지정한다.

```bash
D=runs/simcc_pose/joint_1216.djHZuw
export PYTHONPATH="$PWD/$D:$PWD/$D/src"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

인덱스는 이미 생성되어 있다. 데이터가 바뀌면 새 경로에 다시 만든다.

```bash
.venv/bin/python "$D/training/joint_index.py" "$D/index"
```

단기 성능 측정은 가중치를 저장하지 않는다. 모델과 표본을 같은 시드로 초기화한다.

```bash
for mode in fast baseline; do
  .venv/bin/python -u "$D/training/train_joint.py" --index "$D/index" --profile --mode "$mode" --seed 73 --warmup 25 --steps 225
done
```

본 학습은 별도 명령으로 실행한다. 출력 디렉터리가 이미 있으면 중지한다.

```bash
.venv/bin/python -u "$D/training/train_joint.py" --index "$D/index" --out "$D/model" --mode fast --epochs 60
```

## 데이터와 출력

- 학습 305,378건 중 281,000건은 3D 라벨이 있다. 검증 9,552건 중 1,560건은 FreiHAND의 3D 라벨이 있다. 나머지는 2D 손실만 사용한다.
- InterHand는 mm를 m로 바꾸고 AnyHand는 앞 세 좌표만 사용한다. 회전과 반전은 3D의 XY에도 적용한다. 깊이는 카메라에서 멀어지는 방향이 양수다.
- 검증은 정답 크롭의 PCK@0.05와 손목 기준 MPJPE(mm)를 별개로 기록한다. `best.pt`는 PCK 최대, `best_3d.pt`는 MPJPE 최소다. 종료 시 각각 ONNX로 내보낸다. 검증 점수는 실사용 추적 정확도와 다르다.
- ONNX는 기존 twostage 백엔드에서 `--align --pose-imgsz 192`로 사용한다. 다섯 출력 이름이 일치하면 회전을 되돌리고 PostProcessor를 자동 활성화한다. 좌우 손 분류는 포함하지 않아 조명 축은 `radial-thumb`을 쓴다.
- 단기 측정에서 RTX 5060 Ti, 배치 128, 워커 8로 baseline 160.34ms, fast 90.99ms를 기록했다. 한 에포크 예상 시간은 2,386배치와 검증 시간을 합산한 값이다. 초기화, 저장, 내보내기, 외부 평가 시간은 별도다. 로그는 로컬 `results/joint_1216/`에 있다.
