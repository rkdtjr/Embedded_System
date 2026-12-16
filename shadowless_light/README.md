# Dynamic Shadowless Light — 실행 가이드 (Pi 5 → Pico → 서보 4개)

```
[shadowless_ai.run (Python, AI)] --unix socket--> [shadowless_ctrl (C, wiringPi)] --USB 시리얼--> [Pico] --PWM--> 서보 4개
```

## 화면 기반 추적 및 2단계 모델 선택

`shadowless_ai.run`은 1단계 검출기(`--detector`)와 2단계 자세 모델(`--pose`)을 각각 지정해 조합한다.
- 단독 MediaPipe: `--pose data/models/hand_landmarker.task` (`--detector` 생략)
- YOLO + MediaPipe: `--detector <yolo_ncnn> --pose data/models/hand_landmarks_detector.tflite`
- YOLO + ONNX(SimCC / Joint-3D): `--detector <yolo_ncnn> --pose <model.onnx> --align --smooth-rotation`

Python 비전 런타임은 작업점, 손바닥 기반 광학 거리, 손바닥 잘림 여부, 3D `radial-thumb` 조명축을 계산해 Unix 소켓(`O,...`)으로 C 제어 데몬(`shadowless_ctrl`)에 보낸다. 4축 순기구학·손목 조준 IK·구–구 교차원 1D J1/J2 계획·거리 EMA·`shrink-lock`·0.4초 이탈 유지·50Hz 워치독은 모두 C(`shadowless_control.c` + `shadowless_ctrl.c`)에서 수행한다.

3D 모델(MediaPipe, 5출력 Joint-3D)은 `postproc.py`에서 3D 뼈 길이 게이트(10프레임 학습 후 로그 중앙값 0.45 초과 시 드롭, 완전 이탈 시 기준 초기화), 5프레임 hold, 2D·3D One Euro 평활을 거친다. `--no-postproc`로 전체를 끄거나 `--no-filter`/`[f]`로 평활만 끌 수 있다.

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
./shadowless_ctrl --target-dist-mm 320 --max-speed-deg-s 45 --camera-yaw-deg 180
# 터미널 2
PYTHONPATH=src .venv/bin/python -m shadowless_ai.run --detector <yolo_ncnn> --pose <pose.onnx> --align --smooth-rotation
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
