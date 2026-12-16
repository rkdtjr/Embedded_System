# Dynamic Shadowless Light — 실행 가이드 (Pi 5 → Pico → 서보 4개)

```
[shadowless_ai.run (Python, AI)] --unix socket--> [shadowless_ctrl (C, wiringPi)] --USB 시리얼--> [Pico] --PWM--> 서보 4개
```

## 화면 기반 추적

`shadowless_ai.run`은 엄지·검지로 계산한 화면상 작업점을 추적하고 손바닥의 픽셀 크기로 팔 높이를 조절한다. 기본 목표는 336mm, 허용 편차는 ±20mm다. 손의 크기에 따라 실제 간격이 달라진다. 3D 관절이 있으면 손바닥 기울기로 줄어든 길이를 보정한다. `--hand-scale`로 손 크기를 보정할 수 있다. 손바닥 크기(거리의 역수)는 프레임마다 0.3 가중치의 지수 이동 평균(EMA)으로 평활하고, 0.5초 넘게 추정하지 못하면 현재 거리를 목표로 보고 높이를 유지한다. 목표보다 가까웠던 손이 0.3초 안에 0.55배 아래로 작아지면 가까이서 손가락만 잡은 것으로 보고, 크기가 돌아오거나 2초가 지날 때까지 다가가지 않는다(물러나는 것은 허용, HUD `shrink-lock`). 손목과 손가락 뿌리 5점 중 화면 안이 4점보다 적으면 손바닥이 잘린 것으로 보고 손을 목표보다 최소 e^0.15배(약 1.16배) 크게 본 거리로 물러난다(HUD `cropped`).

기존 2단계 실행 인자에 `--mp-hybrid`를 추가하면 YOLO로 손 영역과 회전을 정하고 MediaPipe로 관절을 구한다. `--conf 0.30`과 `--mp-presence-conf 0.30`이 이 옵션의 기본값이다. 손을 놓쳐도 0.4초 동안 마지막 계획 자세로 계속 움직이고, 그 뒤에 HOLD한다. MediaPipe에는 `ai-edge-litert`와 `--landmark-model`로 지정한 손 랜드마크 모델이 필요하다. 기본 경로는 `data/models/hand_landmarks_detector.tflite`이며 `.task`도 지원한다.

화면에 표시되는 청록색 화살표는 광원을 둘 손 축의 화면 투영이다. 축은 `--light-axis`로 고른다. `radial-thumb`(기본)은 엄지를 뺀 네 손가락 뿌리(검지·중지·약지·새끼)를 최소제곱으로 지나는 직선 방향(새끼→검지)과, 새끼 뿌리를 그 직선에 사영한 점에서 엄지 뿌리(MCP)로 가는 방향을 단위 벡터로 반반 합친 방향이다. `normal`은 손목과 검지·소지 뿌리에서 구한 손바닥 법선이며 좌우 손 판정이 3프레임 연속 같아야 쓴다. `radial`은 새끼 뿌리에서 검지 뿌리로 가는 벡터, `ulnar`는 그 반대다. 3D 관절이 없는 자세 모델에서는 관절의 화면 광선을 작업점 높이의 수평면과 만나게 해서 축을 구하며 법선 모드는 쓸 수 없다.

`mediapipe`·`hybrid` 및 5출력 3D `twostage` 백엔드는 검출 뒤에 `postproc.py`를 거친다. 첫째, 이미지 깊이를 포함한 3D 뼈 길이 비율이 평소 값과 로그 중앙값으로 0.45 넘게 다르면 버린다(좋은 프레임 10개로 익힌 뒤부터; 완전 이탈 시 기준을 초기화한다). 둘째, 5프레임까지 놓치면 직전 값을 이어 붙이고 HUD에 `HOLD`를 띄운다. 셋째, 2D·3D 관절에 One Euro 필터(1.5Hz, β 0.06)를 건다. `--no-postproc`로 전체를 끄거나 `--no-filter`/`[f]`로 평활만 끌 수 있다.

## 1. 배선

> **Pico는 3.3V 전용입니다.** 어떤 핀에도 5V를 넣지 마세요. 서보 전원은 반드시 외부 전원에서.

| 선 | 꽂을 곳 |
|---|---|
| J1 바닥 요 MG996R 신호선 (주황/노랑) | Pico **GP5** = 물리 **7번** 핀 |
| J2 팔 피치 MG996R 신호선 | Pico **GP4** = 물리 **6번** 핀 |
| J3 손목 롤 SG90 신호선 | Pico **GP3** = 물리 **5번** 핀 |
| J4 손목 피치 SG90 신호선 | Pico **GP2** = 물리 **4번** 핀 |
| 서보 4개 빨간 선 (+) | 외부 전원 **+** (5~6V, 4A 이상) |
| 서보 4개 갈색/검정 선 (GND) | 외부 전원 **−** |
| 외부 전원 **−** | Pico **GND** = 물리 **3번** 핀 (또는 8번) |
| Pico USB | Pi 5 USB 포트 (통신 + Pico 전원) |
| (선택) LED 드라이버 PWM 입력 | Pico **GP6** = 물리 **9번** 또는 **GP15** = 물리 **20번** 핀 |

물리 핀 번호는 Pico를 USB 커넥터가 위로 오게 놓았을 때 왼쪽 위가 1번, 아래로 내려가며 2, 3, 4 … 입니다.

## 2. Pico 펌웨어 올리기

1. Arduino IDE → 환경설정 → 추가 보드 관리자 URL에
   `https://github.com/earlephilhower/arduino-pico/releases/download/global/package_rp2040_index.json` 추가
2. 보드 매니저에서 **Raspberry Pi Pico/RP2040** (Earle Philhower) 설치, 보드는 **Raspberry Pi Pico** 선택
3. `shadowless_pico` 폴더 안의 `shadowless_pico.ino`를 열어 업로드
   (처음 올릴 때는 BOOTSEL 버튼을 누른 채 USB를 꽂으면 됩니다)
4. 시리얼 모니터(115200)에서 `READY` 확인 후, 하나씩 시험:
   - `S,900,900,1200,900` → J4 손목 피치만 120도
   - `S,900,900,900,1200` → J3 손목 롤만 120도
   - `S,900,1200,900,900` → J2 팔 피치만 120도
   - `S,1200,900,900,900` → J1 바닥 요만 120도
   - `S,900,900,900,900` → 전부 90도로 복귀

시리얼 슬롯 순서는 J1, J2, J4, J3입니다. 이전 펌웨어와 핀 배치가 다르므로 업로드 전에 배선을 확인하세요.

## 3. Raspberry Pi 5

```bash
gcc -O2 -Wall -o shadowless_ctrl shadowless_ctrl.c shadowless_control.c -lwiringPi -lpthread -lm
```

## 4. 실행 순서

```bash
# 터미널 1 (Arduino IDE 시리얼 모니터는 닫아 둘 것)
./shadowless_ctrl                 # Pico 포트가 다르면 ./shadowless_ctrl /dev/ttyACM1
# 터미널 2
PYTHONPATH=src .venv/bin/python -m shadowless_ai.run --backend twostage --model-path <yolo_ncnn> --pose-model <pose.onnx> --align --smooth-rotation
```

핀치하면 `[ctrl] TRACK ...`, 손을 떼면 `HOLD`(현재 자세 유지). Ctrl+C로 종료하면 초기 자세로 돌아갑니다.
포트 권한 오류가 나면 `sudo usermod -aG dialout $USER` 후 재로그인. Pico 포트는 `ls /dev/ttyACM*`로 확인.

## 5. 처음 돌릴 때 조정할 것 (`shadowless_ctrl.c` 맨 위)

1. **관절 부호**: 각 축이 반대로 움직이면 `JOINT_SIGN`의 해당 항목을 `-1.0`으로 변경
2. **허용 각도**: 논리 범위(`MIN_LOGICAL_DEG / MAX_LOGICAL_DEG`: J1 `±90°`, J2 `-30°~+45°`, J3/J4 `±60°`)와 Pico `CFG`의 `minDeg/maxDeg`를 같이 맞춤 (J2 기본 부호 `-1.0`, Pico `ARM` 범위 `45~120°`)
3. **최대 속도**: `MAX_SPEED_DEG_S` (기본 `45°/s`)와 Pico `CFG`의 `maxSpeed`를 함께 조정
4. **서보 펄스 폭**: 0도/180도가 실제와 다르면 Pico 펌웨어 `CFG`의 minUs/maxUs 조정 (MG996R 500~2500, SG90 500~2400)
5. **카메라 장착 회전**: 실물 카메라 영상 회전이 시뮬과 다르면 AI 실행 시 `--camera-yaw-deg`로 보정

> 처음엔 `MAX_SPEED_DEG_S`를 20~30 정도로 낮춰 놓고 관절 부호부터 확인하는 걸 권장합니다.

## 6. 공개 데이터 자동 벤치마크

[촬영 없이 근접·잘림·자세·배경 평가 실행하기](benchmarks/README.md)
