# Dynamic Shadowless Light — 실행 가이드 (Pi 5 → Pico → 서보 4개)

```
[project.py (Python, AI)] --unix socket--> [shadowless_ctrl (C, wiringPi)] --USB 시리얼--> [Pico] --PWM--> 서보 4개
```

## 1. 배선

> **Pico는 3.3V 전용입니다.** 어떤 핀에도 5V를 넣지 마세요. 서보 전원은 반드시 외부 전원에서.

| 선 | 꽂을 곳 |
|---|---|
| 바닥 회전 MG996R 신호선 (주황/노랑) | Pico **GP2** = 물리 **4번** 핀 |
| 팔 관절 MG996R 신호선 | Pico **GP3** = 물리 **5번** 핀 |
| 헤드 피치 SG90 신호선 | Pico **GP4** = 물리 **6번** 핀 |
| 헤드 요 SG90 신호선 | Pico **GP5** = 물리 **7번** 핀 |
| 서보 4개 빨간 선 (+) | 외부 전원 **+** (5~6V, 4A 이상) |
| 서보 4개 갈색/검정 선 (GND) | 외부 전원 **−** |
| 외부 전원 **−** | Pico **GND** = 물리 **3번** 핀 (또는 8번) |
| Pico USB | Pi 5 USB 포트 (통신 + Pico 전원) |
| (선택) LED 드라이버 PWM 입력 | Pico **GP15** = 물리 **20번** 핀 |

물리 핀 번호는 Pico를 USB 커넥터가 위로 오게 놓았을 때 왼쪽 위가 1번, 아래로 내려가며 2, 3, 4 … 입니다.

## 2. Pico 펌웨어 올리기

1. Arduino IDE → 환경설정 → 추가 보드 관리자 URL에
   `https://github.com/earlephilhower/arduino-pico/releases/download/global/package_rp2040_index.json` 추가
2. 보드 매니저에서 **Raspberry Pi Pico/RP2040** (Earle Philhower) 설치, 보드는 **Raspberry Pi Pico** 선택
3. `shadowless_pico` 폴더 안의 `shadowless_pico.ino`를 열어 업로드
   (처음 올릴 때는 BOOTSEL 버튼을 누른 채 USB를 꽂으면 됩니다)
4. 시리얼 모니터(115200)에서 `READY` 확인 후, 하나씩 시험:
   - `S,900,900,900,1200` → 헤드 요만 120도
   - `S,900,900,1200,900` → 헤드 피치만 120도
   - `S,900,1200,900,900` → 팔 관절만 120도
   - `S,1200,900,900,900` → 바닥만 120도
   - `S,900,900,900,900` → 전부 90도로 복귀

엉뚱한 서보가 움직이면 신호선 위치를 바꿔 꽂으면 됩니다.

## 3. Raspberry Pi 5

```bash
gcc -O2 -Wall -o shadowless_ctrl shadowless_ctrl.c -lwiringPi -lpthread -lm
```

## 4. 실행 순서

```bash
# 터미널 1 (Arduino IDE 시리얼 모니터는 닫아 둘 것)
./shadowless_ctrl                 # Pico 포트가 다르면 ./shadowless_ctrl /dev/ttyACM1
# 터미널 2
python3 project.py
```

핀치하면 `[ctrl] TRACK ...`, 손을 떼면 `HOLD`(현재 자세 유지). Ctrl+C로 종료하면 초기 자세로 돌아갑니다.
포트 권한 오류가 나면 `sudo usermod -aG dialout $USER` 후 재로그인. Pico 포트는 `ls /dev/ttyACM*`로 확인.

## 5. 처음 돌릴 때 조정할 것 (`shadowless_ctrl.c` 맨 위)

1. **방향 부호**: 빨간 점을 화면 오른쪽에 두었을 때 조명이 점에서 멀어지면 `YAW_SIGN`을 `-1.0`으로. 위/아래는 `PITCH_SIGN`
   (project.py가 화면을 좌우 반전하므로 부호가 반대로 나올 수 있음)
2. **넘겨받기 방향**: 헤드가 많이 꺾였을 때 바닥/팔 관절이 엉뚱한 쪽으로 돌면 `BASE_FOLLOW_SIGN` / `MID_FOLLOW_SIGN`을 `-1.0`으로
3. **반응 속도**: 느리면 `KP_WRIST`↑, 떨리거나 지나치면 `KP_WRIST`↓ 또는 `DEADBAND`↑
4. **허용 각도**: `MIN_DEG / MAX_DEG` (Pi 쪽)와 `CFG`의 min/max (Pico 쪽)를 같이 수정. 팔 관절은 현재 30~150도
5. **서보 펄스 폭**: 0도/180도가 실제와 다르면 Pico 펌웨어 `CFG`의 minUs/maxUs 조정 (MG996R 500~2500, SG90 500~2400)

> 처음엔 `MAX_SPEED`(Pi 쪽)를 30 정도로 낮춰 놓고 방향부터 확인하는 걸 권장합니다.

## 6. 공개 데이터 자동 벤치마크

[촬영 없이 근접·잘림·자세·배경 평가 실행하기](benchmarks/README.md)

## 7. 선택 사항 — 실제 환경에서 손 자세 학습

[Pi 카메라·웹캠 촬영, 관절 검수, SimCC 미세조정 및 평가](training/REAL_POSE.md)

## 8. 웹캠 손 관절 추적 데모

YOLO 256 NCNN으로 손을 찾고 FPN SimCC 192 ONNX로 관절 21개를 추정한다.
서보와 Pico 없이 웹캠으로 실행할 수 있다. Python 3.11 또는 3.12와 GUI 환경이 필요하다.

[Releases](https://github.com/rkdtjr/Embedded_System/releases)에서 `webcam-hand-tracking.zip`을 받아
`shadowless_light/`에 저장하고 이 폴더에서 실행한다. WSL에서는 웹캠을 먼저 연결한다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
unzip webcam-hand-tracking.zip
bash benchmarks/demo_fpn.sh
```

R은 회전 안정화, F는 관절 필터, Q는 종료다. [실행 및 측정 가이드](benchmarks/fpn_runtime.md)에서 설정을 확인할 수 있다.

별도 파일 `hand-pose-fpn-192.pt`는 관절 모델의 재학습용 체크포인트다. 데모에는 ZIP만 필요하다.
