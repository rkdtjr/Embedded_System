# Dynamic Shadowless Light — 실행 가이드 (Pi 5 → Pico → 서보 4개)

```
[project.py (Python, AI)] --unix socket--> [shadowless_ctrl (C, wiringPi)] --USB 시리얼--> [Pico] --PWM--> 서보 4개
```

## 화면 기반 추적 (현재 기본값)

`shadowless_ai.run`의 `--control-mode image2d`는 월드 모델과 HandWorldBelief를 로드하지 않는다. 엄지·검지로 계산한 화면상 작업점을 추적하고 손바닥의 픽셀 크기로 팔 높이를 조절한다. 기본 목표는 210mm의 1.6배인 336mm, 허용 편차는 ±20mm다. 손의 크기에 따라 실제 간격이 달라진다. 3D 관절이 있으면 손바닥 기울기로 줄어든 길이를 보정한다. `--hand-scale`로 손 크기를 보정할 수 있다. 손바닥 크기(거리의 역수)는 `lamp-control`처럼 프레임마다 0.3 가중치의 지수 이동 평균(EMA)으로 평활하고, 0.5초 넘게 추정하지 못하면 현재 거리를 목표로 보고 높이를 유지한다. `lamp-control`의 두 안전장치도 따른다. 목표보다 가까웠던 손이 0.3초 안에 0.55배 아래로 작아지면 가까이서 손가락만 잡은 것으로 보고, 크기가 돌아오거나 2초가 지날 때까지 다가가지 않는다(물러나는 것은 허용, HUD `shrink-lock`). 손목과 손가락 뿌리 5점 중 화면 안이 4점보다 적으면 손바닥이 잘린 것으로 보고 손을 목표보다 최소 e^0.15배(약 1.16배) 크게 본 거리로 물러난다(HUD `cropped`). 가림 판정은 사용하지 않는다.

기존 2단계 실행 인자에 `--mp-hybrid`를 추가하면 YOLO로 손 영역과 회전을 정하고 MediaPipe로 관절을 구한다. `--conf 0.30`과 `--mp-presence-conf 0.30`이 이 옵션의 기본값이다. YOLO 관절점 대체와 검출 누락 중 예측 추적은 사용하지 않는다. image2d에서는 손을 놓쳐도 0.4초 동안 마지막 계획 자세로 계속 움직이고, 그 뒤에 HOLD한다. MediaPipe에는 `ai-edge-litert`와 `--landmark-model`로 지정한 손 랜드마크 모델이 필요하다. 기본 경로는 `data/models/hand_landmarks_detector.tflite`이며 `.task`도 지원한다.

화면에 표시되는 청록색 화살표는 광원을 둘 손 축의 화면 투영이다. 축은 `--light-axis`로 고른다. `normal`(기본)은 손목과 검지·소지 뿌리에서 구한 손바닥 법선이다. `radial`은 새끼 뿌리에서 검지 뿌리로 가는 벡터(검지·엄지 쪽), `ulnar`는 그 반대(새끼손가락 쪽), `radial-thumb`은 엄지를 뺀 네 손가락 뿌리(검지·중지·약지·새끼)를 최소제곱으로 지나는 직선 방향(새끼→검지)과, 새끼 뿌리를 그 직선에 사영한 점에서 엄지 뿌리(MCP)로 가는 방향을 단위 벡터로 반반 합친 방향이다. 법선은 좌우 손 판정이 3프레임 연속 같아야 쓰고, 나머지는 두 점의 차이라 판정이 필요 없다. 3D 관절이 없는 자세 모델(`twostage` 등)에서는 관절의 화면 광선을 작업점 높이의 수평면과 만나게 해서 축을 구하며, 손이 수평에 가깝다고 가정하고 법선 모드는 쓸 수 없다. 축과 작업점은 현재 관절각의 기구학으로 월드 좌표에 옮겨 짧게 평활한다. 매 프레임 J1·J2 전체 범위를 5° 격자로 훑고 1° 간격으로 다듬어, 손목을 작업점에 조준했을 때 거리 범위 이탈, 축과 광원 방향의 차이, 손목 꺾임, 현재 자세에서의 이동량을 합한 비용이 가장 낮은 자세를 고른다. 닿지 않는 방향이면 닿는 범위에서 가장 가까운 자세로 간다. 새 자세가 기존 목표보다 확실히 나을 때만 목표를 바꾸고(0.05 + 비용의 15%), 목표와 2° 넘게 차이 날 때 움직이기 시작해 0.5° 안에서 멈춘다. J3·J4는 작업점을 계속 조준하며(화면 오차 5%에서 시작, 2%에서 멈춤), J1·J2가 움직일 때는 조준 IK로 미리 따라간다. 축이 책상을 향하면 정렬하지 않고, 35°보다 낮으면 35° 높이에서 비춘다. HUD는 선택한 축 이름과 광원 방향과 그 축 사이의 각을 보여 준다. 팔이 베이스를 중심으로 돌기 때문에 베이스 반대쪽(+X)을 향한 축은 정면에서 비출 수 없고, 베이스 쪽도 거리 범위 안에서는 거의 닿지 않는다. 좌우로는 약 50°까지 따라간다. 이 방식으로는 작업물 가림 여부를 알 수 없다.

`mediapipe`·`hybrid` 백엔드는 검출 뒤에 `lamp-control` 브랜치의 `hand_tracking/postproc.py`와 같은 출력 다듬기(`postproc.py`)를 거친다. 첫째, 이미지 깊이를 포함한 3D 뼈 길이 비율이 그 손의 평소 값과 로그 중앙값으로 0.45 넘게 다르면 버린다(좋은 프레임 10개로 평소 값을 익힌 뒤부터). 둘째, 5프레임까지 놓치면 직전 값을 이어 붙이고 HUD에 `hold`를 띄운다. 이어 붙인 값으로는 J1·J2 목표를 새로 정하지 않고 기존 목표로 계속 간다. 셋째, 21개 관절에 One Euro 필터(1.5Hz, β 0.06)를 건다. 이때 추적기 자체의 관절 평활은 끈다. `--no-postproc`로 끌 수 있다.

## 작업물 기준 4축 제어

`python -m shadowless_ai.run`의 `--control-mode world4axis`에서 사용한다. 아래의 `project.py`는 기존 2D 경로다. [동작과 비교 실험](benchmarks/workpiece_audit.md)을 참고한다.

- `FRONT`는 손바닥이 작업물 뒤에 오는 자세, `SIDE`는 손을 피해 측면에서 비추는 자세다. 두 경우 모두 설정한 거리 범위 안에서만 새 목표각을 보낸다. `HOLD`에서는 현재 각도를 유지한다.
- `--target-dist-mm 210 --distance-tolerance-mm 20`으로 광원과 작업물 사이의 목표 거리 및 허용 편차를 지정한다.
- `--work-offset-palm-mm 45 --work-offset-radial-mm 0`으로 손 중심 기준의 작업물 위치를 지정한다. 엄지 쪽에서 작업하면 두 번째 값을 늘린다.
- `--stationary-camera --socket-path /tmp/shadowless_amodal_demo.sock`은 중립 자세에 카메라를 고정하고 별도의 미리보기 소켓으로 명령을 보낼 때 사용한다. HUD의 W와 d는 추정 작업물 좌표와 목표 자세에서의 거리다.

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

1. **관절 부호**: 각 축이 반대로 움직이면 `JOINT_SIGN`의 해당 항목을 `-1.0`으로 변경
2. **허용 각도**: 논리 범위(`MIN_LOGICAL_DEG / MAX_LOGICAL_DEG`: J1 `±90°`, J2 `-30°~+45°`, J3/J4 `±60°`)와 Pico `CFG`의 `minDeg/maxDeg`를 같이 맞춤 (J2 기본 부호 `-1.0`, Pico `ARM` 범위 `45~120°`)
3. **최대 속도**: `MAX_SPEED_DEG_S` (기본 `45°/s`)와 Pico `CFG`의 `maxSpeed`를 함께 조정
4. **서보 펄스 폭**: 0도/180도가 실제와 다르면 Pico 펌웨어 `CFG`의 minUs/maxUs 조정 (MG996R 500~2500, SG90 500~2400)
5. **카메라 장착 회전**: 실물 카메라 영상 회전이 시뮬과 다르면 AI 실행 시 `--camera-yaw-deg`로 보정

> 처음엔 `MAX_SPEED_DEG_S`를 20~30 정도로 낮춰 놓고 관절 부호부터 확인하는 걸 권장합니다.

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
