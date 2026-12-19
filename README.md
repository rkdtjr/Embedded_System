# 손 추적 기반 조명 위치 및 방향 제어 시스템

임베디드시스템 5조. 카메라로 손을 추적하여 작업 영역에 대한 조명 방향과 거리를 자동 제어하는 4축 로봇 스탠드

![글씨를 쓰는 손을 따라 이동하는 램프](docs/images/demo_writing.gif)

목차

1. [프로젝트 개요](#1-프로젝트-개요)
2. [시스템 구성](#2-시스템-구성)
3. [온디바이스 AI 구현](#3-온디바이스-ai-구현)
4. [멀티태스킹 및 동기화 구현](#4-멀티태스킹-및-동기화-구현)
5. [빌드 및 실행 방법](#5-빌드-및-실행-방법)
6. [데모 소개](#6-데모-소개)
7. [문제점, 해결 방안 및 한계](#7-문제점-해결-방안-및-한계)
8. [팀원 및 역할](#8-팀원-및-역할)

## 저장소 구성

| Path | Description |
|---|---|
| [src/shadowless_ai](src/shadowless_ai/) | On-device hand tracking, post-processing, and observation sender (Python, Pi 5) |
| [src/control](src/control/) | 4-axis kinematics, IK, trajectory planner, and 50Hz motor control daemon (C, wiringPi) |
| [src/pico](src/pico/) | 4-axis servo & LED PWM firmware (Raspberry Pi Pico) |
| [train](train/) | Joint-3D / YOLO model training and HInt 80-case benchmarks |
| [tests](tests/) | C (ASan/UBSan) and Python invariant tests |
| [check.sh](check.sh) | Ruff, Pyright, Clang Static Analyzer, and test runner |
| [docs](docs/) | README 그림·데모 영상 |

---

## 1. 프로젝트 개요

### 개발 배경

- 필기, 납땜, 부품 조립 작업 시 손 그림자로 인한 작업 영역 시인성 저하
- 고정형 스탠드는 작업 위치 변화에 따른 조명 위치 조절을 사용자가 직접 해야 함

### 개발 목적

- 사용자 손의 위치 및 자세를 추적하는 4축 로봇 스탠드 개발
- 작업 영역에 대한 조명 방향 및 거리 자동 제어
  - 손 위치와 자세가 바뀌면 조명이 이동하여 작업 영역을 비춤

### 주요 기능

- Raspberry Pi 5 온디바이스 손 추적: YOLO11n-pose와 Joint-3D로 손 관절 21점 추정
- 관측값 계산: 작업점, 손까지 거리, 손바닥 잘림 여부, 조명축
- 순기구학, 해석적 손목 IK, 받침·팔 자세 계획 기반 4축 각도 결정
  - 작업점까지 목표 거리 320 mm 유지
- 손 미검출 0.4 s 경과 시 정지, 통신 300 ms 단절 시 HOLD, 종료 시 홈 자세 복귀

### 제안 대비 변경 사항

| 항목 | 제안서 | 최종 구현 |
|---|---|---|
| 구동부 | 베이스 스텝 모터 + 전용 드라이버, 나머지 3축 서보를 PCA9685로 PWM 출력 | MG996R 2개, SG90 2개를 Pico가 직접 PWM 제어. 서보는 외부 전원 사용 |
| 장치 연결 | 카메라–Pi 5 USB, Pi 5–MCU UART | 카메라–Pi 5 CSI, Pi 5–Pico USB 시리얼 |
| 손 인식 | 왼손, 오른손 동시 지원 | 한 번에 한 손만 추적 (`num_hands=1`) |
| IPC 및 제어 | Python이 손 정보 전달, C가 조명 목표 위치 계산 | Python이 작업점·거리·조명축 계산 후 Unix 소켓으로 전달, C가 4축 각도 계산 |
| LED 밝기 | 손 위치와 자세에 따른 동적 밝기 조절 | 고정 밝기, 종료 시 소등 |

- 프로젝트 개발 기간, 구현 난이도, 부품 배송 기간을 고려하여 일부 기능 조정

---

## 2. 시스템 구성

### 2.1 전체 구조

![시스템 개요](docs/images/overview.png)

- Raspberry Pi 5: 손 인식, 관절 목표 각도 계산, Pico에 각도 명령 전송
- Pico: 서보 4개, LED PWM 출력
- 헤드 카메라 영상이 다시 Pi 5로 입력되는 폐루프 구조

### 2.2 하드웨어 구성

![하드웨어 구성도](docs/images/hw_diagram.png)

| 부품 | 수량 | 용도 |
|---|---:|---|
| Raspberry Pi 5 (8 GB) | 1 | 손 추적, 제어 데몬 실행 |
| Raspberry Pi Camera Module 3 (IMX708) | 1 | 헤드 장착, 손 및 작업 영역 촬영 |
| Raspberry Pi Pico 2 H | 1 | 시리얼 명령 수신, 서보·LED PWM 생성 |
| MG996R | 2 | J1 베이스 Yaw, J2 팔 Pitch |
| SG90 | 2 | J3 헤드 Roll, J4 헤드 Pitch |
| HW-269 LED 모듈 | 1 | 작업 영역 조명 |
| DC 어댑터 5 V 5 A | 1 | 서보, LED 전원 |
| 전해 커패시터 1000 µF | 1 | 서보 구동 시 전원 전압 변동 완화 |
| USB-C 어댑터 | 1 | Pi 5 전원 |


| 연결 | 방식 | 사양 |
|---|---|---|
| 카메라 → Pi 5 | CSI-2 | 640×360 출력, 센서 전체 모드 2304×1296 |
| Pi 5 ↔ Pico | USB 시리얼 (CDC) | 115200 bps, `/dev/ttyACM0`, Pico 전원 겸용 |
| Pico → 서보 | PWM | 50 Hz, 20 ms 주기 각도 갱신 |
| Pico → LED | PWM | 1 kHz, 0~255 |
| 전원 | 2계통 분리 | 서보·LED 외부 5 V 5 A, Pi 5 USB-C |
| 접지 | 공통 GND | 외부 전원, 서보, LED, Pico GND 연결 |

#### 회로 및 핀 배치

![회로도](docs/images/schematic.png)

| 관절 | 서보 | Pico 핀 | 논리 각도 범위 | 펄스 폭 |
|---|---|---|---|---|
| J1 베이스 Yaw | MG996R | GP5 | −90° ~ +90° | 500 ~ 2500 µs |
| J2 팔 Pitch | MG996R | GP4 | −30° ~ +45° | 500 ~ 2500 µs |
| J3 헤드 Roll | SG90 | GP3 | −60° ~ +60° | 500 ~ 2400 µs |
| J4 헤드 Pitch | SG90 | GP2 | −60° ~ +60° | 500 ~ 2400 µs |
| LED | HW-269 | GP15 | 0 ~ 255 | 1 kHz |

#### 실제 구성

![실물 램프와 전원·서보 제어부](docs/images/lamp_hardware.jpg)

#### 기구 설계

![기구 구조도](docs/images/mechanism.png)

- 4자유도 구조, 어깨 높이 280 mm, 앞 링크 230 mm
  - 앞 링크는 카메라 케이블 길이 500 mm 제한과 프린터 출력 크기 236 mm 제한으로 250 mm에서 230 mm로 축소
- 서보 토크를 고려하여 베이스·팔에 MG996R, 헤드 2축에 SG90 배치
- 무게추(동전 최대 18개)로 J2 부하 감소
- build123d 코드(`cad_lamp.py`)로 부품 생성 및 간섭 검사
  - 출력 부품 13개, Solid PLA 기준 약 782 g
- 관절 속도 최대 45 °/s (C 데몬, Pico 양쪽에서 제한)

#### 전원 예산

| 부품 | 동작 전류 | 스톨 전류(Stall Current) |
|---|---|---|
| MG996R × 2 | 각 0.5 ~ 0.9 A | 각 약 2.5 A |
| SG90 × 2 | 각 0.1 ~ 0.25 A | 각 약 0.65 A |
| 합계 | 약 1.2 ~ 2.3 A | 약 6.3 A |

- 데이터시트 기준. LED 전류 미포함
- 정상 동작 시 5 A 어댑터 용량 이내, 4축 동시 스톨 시 용량 초과

### 2.3 소프트웨어 구성

![데이터 흐름도](docs/images/dataflow.png)

- Python 프로세스 `shadowless_ai.run`: 카메라 캡처, 손 추적, 관측값 계산, 소켓 송신
- C 프로세스 `shadowless_ctrl`: 관측값 수신, 기구학·IK·자세 계획, Pico 명령 전송
- Pico 펌웨어 `shadowless_pico.ino`: 명령 파싱, 관절별 속도 제한, PWM 출력

### 2.4 개발 환경

| 항목 | 버전 |
|---|---|
| Raspberry Pi OS | Debian 13 trixie |
| Python | 3.11 이상 3.14 미만 (`pyproject.toml`), Pi 3.13.5 |
| 추론 런타임 | Ultralytics · NCNN · ONNX Runtime (기본), MediaPipe (선택). 버전은 5.1절에서 확인 |
| gcc | TODO(이강석: Pi 조회) |
| wiringPi | 3.x |
| Pico 빌드·업로드 | arduino-cli, arduino-pico 6.5.0, picotool 2.1.1 |
| build123d | 0.13.0 |
| MuJoCo | 4.0.1 |
| 정적 검사 | Ruff, Pyright, clang `--analyze` |

---

## 3. 온디바이스 AI 구현

### 3.1 손 추적 모델

Raspberry Pi 5에서 두 모델을 순서대로 실행한다. 기본 카메라 입력은 640×360이며, `demo.sh`는 각 모델에 CPU 스레드 2개씩을 지정한다.

| 단계 | 모델 및 런타임 | 입력 | 출력 |
|---|---|---|---|
| 손 검출 | YOLO11n-pose · NCNN | 320×320 | 손 영역과 정렬에 쓸 관절 위치 |
| 관절 추정 | Joint-3D · ONNX Runtime | 회전 정렬한 손 영역 192×192 | 관절 21점의 2D 좌표, 가시성, 손목 기준 3D 좌표 |

Joint-3D는 MobileNetV4로 특징을 추출하고 3층 Transformer 디코더로 각 관절의 위치를 추정한다. 기본 설정에서는 추적이 유지되는 동안 이전 관절 위치로 손 영역을 갱신하고 6프레임마다 다시 검출한다. 추적에 실패하면 즉시 재검출한다. 매 프레임 검출하려면 `./demo.sh --det-interval 1`을 사용한다.

### 3.2 모델 비교 및 선택

초기 YOLO11n + FPN SimCC 구성은 깊이 출력이 없었고, 실물 시험에서 작업점이 화면 가장자리로 이동해 로봇 팔이 관절 한계에 도달했다. 최종 구성에는 손의 3차원 자세를 추정하는 Joint-3D를 사용했다.

비교용 MediaPipe Hand Landmarker는 `./demo.sh --mp`로 실행하며 기본 모드는 VIDEO다.

### 3.3 추론 결과 후처리

![작업점과 조명축](docs/images/hand_axis.png)

작업점과 조명축

```math
\mathbf{T} = \frac{P_4 + P_8}{2}
```

```math
\mathbf{u} = \frac{P_5 - P_{17}}{\lVert P_5 - P_{17} \rVert}, \qquad \mathbf{v} = \frac{P_2 - P_{17}}{\lVert P_2 - P_{17} \rVert}, \qquad \mathbf{a} = \frac{\mathbf{u} + \mathbf{v}}{\lVert \mathbf{u} + \mathbf{v} \rVert}
```

- $`P_k`$: MediaPipe 형식 손 관절 $`k`$번 점 (World 좌표)
- 조명축 $`\mathbf{a}`$는 엄지·검지 쪽에서 조명이 들어오도록 받침·팔 자세 결정에 사용
- 손바닥 잘림: 손목과 손가락 뿌리 5점(0, 5, 9, 13, 17) 중 화면 안 점이 4개 미만이면 잘림으로 판단

손까지 거리

```math
f = \frac{h}{2\tan(\theta_v / 2)} \approx 481.4\ \text{px} \qquad (h = 360\ \text{px},\ \theta_v = 41^\circ)
```

```math
d = \frac{f}{\mathrm{median}_i \left( \dfrac{\ell_i}{s \, L_i \, c_i} \right)}, \qquad c_i = \frac{\lVert \mathbf{p}_{i,xy} \rVert}{\lVert \mathbf{p}_i \rVert}
```

- $`\ell_i`$: 손바닥 구간 $`i`$의 화면 길이 (px)
- $`L_i`$: 평균 손 치수 기준 길이. 0–9 95 mm, 5–17 75 mm, 0–5 96 mm, 0–17 90 mm
- $`s`$: 손 크기 배율 `--hand-scale` (기본 1.0)
- $`c_i`$: World 좌표 구간 벡터 $`\mathbf{p}_i`$의 기울기 보정 계수
- 보정 길이 25 mm 미만 또는 화면 길이 8 px 미만 구간 제외, 유효 구간 2개 이상일 때만 출력

### 3.4 추론 결과에 따른 구동 규칙

| 조건 | 구동 |
|---|---|
| 손 검출 | J3·J4로 작업점 조준, J1·J2로 거리 320 ± 20 mm 및 조명축 정렬 |
| 손바닥 잘림 | 근거리 상태로 판단하여 이격 거리 확보 (깊이 상한 320 / e^0.15 ≈ 275 mm) |
| 0.3 s 내 거리 0.55배 이하 감소 후 급증 | Shrink Lock, 2 s 동안 원거리 방향 변화 차단 |
| 손 미검출 | 0.4 s 동안 받침·팔 이동 유지, 조준 정지 후 HOLD |
| 통신 300 ms 단절 | HOLD, 현재 각도 유지 |
| 종료 신호 | 홈 자세(서보 90°) 명령 1회 전송, LED 소등 |

- LED는 손 검출 여부와 관계없이 고정 밝기

- 제어 주기 처리 순서 (`sl_controller_step`)
  - 거리 필터: 5개 중앙값, Shrink Lock, 역거리 EMA 0.3
  - 화면 조준 오차 계산
  - 작업점 3D 위치 추정: 카메라 광선 × 깊이, 책상 면 아래 제한
  - 조명축 목표: 고도각 35° 이상
  - 받침·팔 자세 계획 `sl_plan_base_pose`, 손목 IK `sl_solve_wrist_aim`
  - 관절별 45 °/s 속도 제한 후 Pico 전송

### 3.5 실측 성능

12월 17일 Raspberry Pi 5 측정 결과다. 당시 자체 모델은 YOLO11n-pose 320과 JointQueryPose를 사용하고 추적 중 6프레임마다 재검출했다.

| 지표 | 모델 | P50 | P75 | P95 |
|---|---|---:|---:|---:|
| Latency (ms) | 자체 모델 | 38.5 | 44.2 | 72.5 |
| | MediaPipe | 41.3 | 45.6 | 49.5 |
| 프레임 간격 백분위의 역수 (FPS) | 자체 모델 | 32.0 | 30.4 | 15.3 |
| | MediaPipe | 27.5 | 27.2 | 25.6 |

- 처음 3프레임을 제외한 구간은 자체 모델 17.9초(유효 490/490), MediaPipe VIDEO 20.3초(유효 522/549)다. 유효 여부는 제어 입력 기준이며 실제 손 등장 여부와 촬영 해상도는 CSV에 기록되지 않았다.
- 지연 시간은 유효 프레임의 촬영부터 서보 명령 송신까지 측정했다. FPS는 전체 프레임 간격(ms)의 각 백분위로 1,000을 나눈 값이다. 따라서 P95 열은 프레임 간격이 긴 경우의 처리율을 나타낸다.
- 제안서 성능 목표 TODO(팀 전체)
- MediaPipe는 P50 기준 자체 모델보다 느리지만 P95 지연 시간 49.5 ms로 편차가 작음
- 현재 기본 구성에서 로그를 수집하려면 두 터미널에서 다음 명령을 각각 실행한다.

```bash
./src/control/shadowless_ctrl /dev/ttyACM0 --perf-log ctrl_perf.csv
./demo.sh --headless --perf-log vision_perf.csv
```

- Python과 C가 동일한 `CLOCK_MONOTONIC` 사용
  - `cam_to_rx_ms`: 촬영부터 C 수신까지, `cam_to_action_ms`: 촬영부터 서보 명령 송신까지
  - 서보 실제 구동 시간은 미포함

---

## 4. 멀티태스킹 및 동기화 구현

### 4.1 프로세스 및 스레드 구조

![프로세스·스레드·IPC 구조](docs/images/multitask_sync.png)

### 4.2 프로세스 및 스레드 분리 목적

- Python, C 프로세스 분리
  - AI 추론과 제어 로직의 독립 실행
  - AI 프로세스 지연 또는 종료 시에도 C 제어기가 300 ms 후 HOLD로 전환
- Python 캡처 스레드
  - 추론 중에도 카메라 프레임 수신 지속, 메인 스레드는 최신 프레임만 처리
- C 수신 스레드와 제어 스레드
  - 비동기 데이터 수신과 제어 주기 분리
  - 신규 관측 데이터 수신 시 즉시 처리, 미수신 시 50 Hz 주기로 통신 상태 확인
- Pico
  - 서보 PWM 타이밍을 Linux 스케줄링과 분리 (Pi 소프트웨어 PWM은 지터로 서보 구동에 부적합)

### 4.3 프로세스 간 통신

#### Python → C: Unix Domain Socket

- AF_UNIX SOCK_DGRAM, `/tmp/shadowless_light.sock`
- 프레임당 메시지 1개, 메시지 단위 전달
- C에서 `unlink` 후 `bind`, Python은 논블로킹 `sendto`
  - 제어기 미실행 또는 수신 버퍼 포화 시 송신 실패를 무시하여 AI 루프 지연 방지

```
O,<seq>,<capture_ms>,<valid>,<tx>,<ty>,<w>,<h>,<dist_mm>,<cropped>,<has_axis>[,<ax>,<ay>,<az>]\n
예) O,1532,812345678,1,301.25,188.40,640,360,318.70,0,1,0.41230,-0.20110,0.88870
```

| 필드 | 내용 |
|---|---|
| `seq`, `capture_ms` | 송신 순번, 촬영 시각(ms, monotonic) |
| `valid` | 손 검출 여부. 미검출 시에도 매 프레임 0으로 전송 |
| `tx`, `ty`, `w`, `h` | 작업점 화면 좌표(px), 영상 크기 |
| `dist_mm` | 손바닥 기반 거리, 계산 불가 시 0 |
| `cropped` | 손바닥 잘림 여부 |
| `has_axis`, `ax`, `ay`, `az` | 카메라 좌표계 조명축 |

#### C → Pico: USB 시리얼

| 명령 | 형식 | 전송 시점 |
|---|---|---|
| 서보 각도 | `S,<J1>,<J2>,<J4>,<J3>\n` (서보 각도 × 10) | 제어 루프 매 주기 |
| LED 밝기 | `L,<0~255>\n` | 값 변경 시 |

- 서보 각도 = 90 + 부호 × 논리 각도 (J2만 부호 −1), 0~180° 제한
- Pico는 값이 4개 미만인 `S` 명령과 47자 초과 명령을 폐기

### 4.4 동기화

| 공유 자원 | 생산자 → 소비자 | 동기화 방식 |
|---|---|---|
| 최신 카메라 프레임 | 캡처 스레드 → 메인 스레드 | `threading.Condition`, `notify_all` / `wait_for` (timeout 50 ms) |
| 최신 관측 패킷 `g_pkt`, 세대 번호 `g_pkt_gen` | 수신 스레드 → 제어 스레드 | `pthread_mutex_t g_pkt_lock` |
| 신규 패킷 알림 | 수신 스레드 → 제어 스레드 | `pthread_cond_t g_pkt_cond`, `pthread_cond_timedwait` (20 ms) |
| 종료 플래그 | 시그널 핸들러 → 모든 루프 | `volatile sig_atomic_t g_running` |

- 큐가 아닌 최신 데이터 1개만 공유하여 누적 데이터 처리로 인한 지연 방지
- mutex 구간에서는 구조체 복사만 수행, 파싱·제어 계산·시리얼 쓰기는 mutex 밖에서 수행
- 조건 변수 시계를 `CLOCK_MONOTONIC`으로 설정하여 시스템 시간 변경에 따른 타임아웃 오류 방지
- `seq`가 증가하고 `capture_ms`가 같거나 큰 패킷만 반영
  - `seq`가 100 이상 감소하면 송신 측 재시작으로 판단
- Pico는 단일 loop에서 수신과 서보 갱신을 번갈아 수행하여 별도 동기화 불필요

### 4.5 핵심 코드

캡처 스레드와 메인 스레드의 최신 프레임 전달
[`src/shadowless_ai/camera.py` L157–L180](src/shadowless_ai/camera.py#L157-L180)

```python
def _capture_loop(self) -> None:                 # 캡처 스레드
    while self._running:
        raw = self._picam2.capture_array()
        ts = time.monotonic()
        ...
        rgb = raw if self._swap_rb else cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        with self._cond:
            self._latest_rgb = rgb
            self._latest_ts = ts
            self._seq += 1
            self._cond.notify_all()

def read(self) -> tuple[bool, np.ndarray | None]:  # 메인 스레드
    with self._cond:
        self._cond.wait_for(
            lambda: self._seq != self._last_read_seq or not self._running,
            timeout=0.05,
        )
        ...
        frame = self._latest_rgb
        ts = self._latest_ts
        self._last_read_seq = self._seq
```

C 수신 스레드의 최신 패킷 갱신
[`src/control/shadowless_ctrl.c` L172–L180](src/control/shadowless_ctrl.c#L172-L180)

```c
pthread_mutex_lock(&g_pkt_lock);
int newer   = d.seq > g_pkt.seq && d.capture_ms >= g_pkt.capture_ms;
int restart = (g_pkt.seq - d.seq) > 100;
if (!g_pkt.has_data || newer || restart) {
    g_pkt = d;
    g_pkt_gen++;
    pthread_cond_signal(&g_pkt_cond);
}
pthread_mutex_unlock(&g_pkt_lock);
```

C 제어 스레드의 대기 및 데이터 유효성 검사
[`src/control/shadowless_ctrl.c` L240–L267](src/control/shadowless_ctrl.c#L240-L267)

```c
pthread_mutex_lock(&g_pkt_lock);
if (g_running && g_pkt_gen == last_gen) {
    /* Wake immediately on new packet; fall back to 50Hz ticks for watchdog/ride-out. */
    pthread_cond_timedwait(&g_pkt_cond, &g_pkt_lock, &deadline);
}
p = g_pkt;
last_gen = g_pkt_gen;
pthread_mutex_unlock(&g_pkt_lock);
...
int fresh = p.has_data && ((now - p.recv_time) * 1000.0 < DATA_TIMEOUT_MS);   /* 300 ms */
if (!fresh) {
    obs_active = sl_controller_step(&ctrl, NULL, now, logical_deg);
} else if (p.seq != last_obs_seq) {
    last_obs_seq = p.seq;
    obs_active = sl_controller_step(&ctrl, p.obs.valid ? &p.obs : NULL, now, logical_deg);
}
...
send_logical_angles(logical_deg);
```

- 제어 계산은 신규 관측 수신 시와 통신 300 ms 단절 시에만 수행
- 동일 패킷으로 깨어난 주기에서는 직전 각도만 재전송

### 4.6 통신 단절 및 종료 처리

- 패킷 300 ms 미수신 시 관측 없음으로 처리, HOLD 전환
- 촬영 후 0.3 s 이상 경과한 프레임은 Python에서 `valid=0`으로 전송
- C 데몬 실행 후 소켓 생성. Python 선실행 시에도 송신 실패를 무시하여 정상 동작
- SIGINT/SIGTERM 수신 시 `g_running = 0`, 스레드 종료 후 홈 자세와 `L,0` 1회 전송
  - 홈 복귀 속도는 Pico 속도 제한 45 °/s를 따름

---

## 5. 빌드 및 실행 방법

### 5.1 사전 준비

- Raspberry Pi OS (Debian 13 trixie)
- 기본 입력은 Pi 카메라(`--source picam --width 640 --height 360`)다. USB 웹캠은 `--source webcam --camera-index 0`으로 선택한다.
- Pi 카메라는 최초 `./setup.sh` 실행 전에 `sudo apt install python3-picamera2`로 준비한다. 시스템 Python에서 `picamera2`를 불러올 수 있으면 설치 스크립트가 새 가상환경에 시스템 패키지를 연결한다. 기존 가상환경은 자동으로 변경되지 않는다.

```bash
# wiringPi 3.x
git clone https://github.com/WiringPi/WiringPi.git
cd WiringPi && ./build debian
sudo apt install ./wiringpi_*.deb
gpio -v

# 시리얼 권한, 재로그인 필요
sudo usermod -aG dialout $USER

# Python 환경 (저장소 루트)
./setup.sh        # 실행만
./setup.sh --ml   # 학습, check.sh 도구 포함

# Pi에 설치된 런타임 버전 확인 (pyproject.toml에서 버전 미고정)
.venv/bin/python -m pip show ultralytics ncnn onnxruntime mediapipe
```

### 5.2 모델 파일

- 기본 모델은 저장소에 포함되지 않는다. 별도로 받은 파일을 아래 경로에 배치한다. 파일이 없으면 `./demo.sh --mp`로 실행할 수 있다.
  - 검출기: `models/hand_detector_320_ncnn_model/` 안에 `model.ncnn.param`, `model.ncnn.bin`, `metadata.yaml`
  - 관절 모델: `models/hand_pose_3d_192.onnx`
- `./demo.sh --mp` 사용 시 MediaPipe 모델: `./setup.sh`가 `data/models/`에 다운로드

### 5.3 Pico 펌웨어

1. Arduino IDE 추가 보드 관리자 URL에 `https://github.com/earlephilhower/arduino-pico/releases/download/global/package_rp2040_index.json` 추가
2. 보드 매니저에서 Raspberry Pi Pico/RP2040/RP2350 (Earle Philhower) 설치 후 Raspberry Pi Pico 2 선택
3. BOOTSEL을 누른 상태로 USB 연결 후 `src/pico/shadowless_pico.ino` 업로드
4. 시리얼 모니터 115200 bps에서 `READY` 확인 후 축별 시험
5. 시험 후 시리얼 모니터 종료 (C 데몬과 포트 동시 사용 불가)

| 명령 | 결과 |
|---|---|
| `S,1200,900,900,900` | J1만 120° |
| `S,900,1200,900,900` | J2만 120° |
| `S,900,900,1200,900` | J4만 120° |
| `S,900,900,900,1200` | J3만 120° |
| `S,900,900,900,900` | 전 축 90° |

### 5.4 빌드 및 검사

```bash
cd src/control
gcc -O2 -Wall -o shadowless_ctrl shadowless_ctrl.c shadowless_control.c -lwiringPi -lpthread -lm
cd ../..
./check.sh
```

- `check.sh`: Ruff, Pyright, C 엄격 컴파일, clang 정적 분석, C 시험(ASan, UBSan), Python 시험
- C 제어 시험 `tests/test_control.c` 통과 확인 (2026-12-18, Windows MinGW gcc 6.3, sanitizer 미적용)

### 5.5 실행 순서

1. 서보 전원 차단 상태에서 배선 및 공통 GND 확인
2. Pico를 Pi 5 USB에 연결
3. 서보 전원 인가
4. C 데몬 실행
5. Python 런타임 실행
6. C 데몬에서 Ctrl+C로 종료, 홈 자세 복귀 및 LED 소등

```bash
# 터미널 1
./src/control/shadowless_ctrl /dev/ttyACM0 --target-dist-mm 320 --max-speed-deg-s 45 --camera-yaw-deg 180

# 터미널 2
./demo.sh          # 자체 모델 (YOLO 검출기 NCNN + 3D 관절 모델 ONNX)
./demo.sh --mp     # MediaPipe Hand Landmarker
```

- 선택 옵션: `--tolerance-mm`, `--perf-log`, `--source webcam`, `--hand-scale`
- `demo.sh`: `PYTHONPATH`, `DISPLAY` 설정 후 `shadowless_ai.run` 실행. 뒤에 붙인 옵션은 `run.py`로 그대로 전달

### 5.6 시뮬레이터

- MuJoCo 램프 모델에 main C 제어기(`shadowless_control.c`)를 수정 없이 연결하여 하드웨어 없이 동작 확인
- 저장소: [Embedded_MuJoCo](https://github.com/rkdtjr/Embedded_MuJoCo)

```bash
git clone https://github.com/rkdtjr/Embedded_MuJoCo.git && cd Embedded_MuJoCo
pip install -r requirements.txt
cd sl_bridge && gcc -std=gnu99 -O2 -o sim_bridge sim_bridge.c shadowless_control.c -lm && cd ..
python demo/demo_follow_app.py --cad
```

- `sl_bridge/shadowless_control.c`는 이 저장소 `338b81b`의 `src/control/shadowless_control.c` 복사본

---

## 6. 데모 소개

### 6.1 실물 데모

- 실물 시험 영상

| 영상 | 내용 |
|---|---|
| ![글쓰기](docs/images/demo_writing.gif) <br> [글쓰기, 47 s](docs/videos/demo_writing.mp4) | 필기 중인 손을 따라 램프 이동 |
| ![어두운 방](docs/images/demo_dark_room.gif) <br> [어두운 환경, 40 s](docs/videos/demo_dark_room.mp4) | 어두운 환경에서 램프 동작과 책상 위 그림자 |
| ![팔 동작](docs/images/demo_arm_raise.gif) <br> [팔 상승·하강, 31 s](docs/videos/demo_arm_raise.mp4) | 손 거리에 따른 J2 상승·하강 |
| ![펜 끝](docs/images/demo_pen_closeup.gif) <br> [펜 끝 확대, 22 s](docs/videos/demo_pen_closeup.mp4) | 필기 중 펜 끝 주변 그림자 |

### 6.2 시뮬레이션 데모

| 영상 | 내용 |
|---|---|
| ![관절 슬라이더](docs/images/mujoco_slider_demo.gif) <br> [관절 조작, 1분 46초](docs/videos/mujoco_slider_demo.mp4) | J1~J4 개별 조작, 작업물 조준, 헤드 카메라 시점 확인 |
| ![손 추종](docs/images/mujoco_follow_demo.gif) <br> [손 추종, 1분 24초](docs/videos/mujoco_follow_demo.mp4) | main 제어기 연결, 손 위치 변경에 따른 4축 추종 |

---

## 7. 문제점, 해결 방안 및 한계

### 7.1 개발 중 문제점 및 해결

손 인식 정확도

- YOLO11n + FPN SimCC 경로 실물 시험에서 작업점이 화면 가장자리로 반복 이동, 관절 한계 도달
  - 원인 미확정
  - MediaPipe 기반 경로로 변경
- 손 모양 변화와 근거리 오검출로 거리 추정값 급변
  - 5개 중앙값 필터, Shrink Lock(0.3 s 내 0.55배, 2 s 유지), 역거리 EMA 0.3 적용
- 1~4프레임 단위 손 미검출
  - Python에서 최대 5프레임 이전 검출값 유지, C에서 0.4 s 이탈 유지

처리 지연

- 추론 중 누적된 이전 프레임 처리로 지연 증가
  - 캡처 스레드와 Condition으로 최신 프레임만 전달, 0.3 s 초과 프레임 제거

하드웨어 및 기구

- 동봉 플라스틱 혼에 M3 나사 체결 불가, J2 혼 나사 조립 곤란
  - 금속 혼(25T) 적용, J2 브래킷 홈·벽 두께 수정, 조립 순서 변경
- J1 흔들림 발생
  - 4.8 mm 스페이서 사용 시 턴테이블이 서보 혼에만 지지됨
  - 4.3 mm 스페이서로 교체하여 턴테이블을 슬라이딩 링에 지지
- LED 기판 뒷면 납땜(약 2.5 mm)으로 어댑터 장착 불가
  - 어댑터 상단 턱 제거, 뒷면 공간 3.5 mm로 재설계

개발 일정

- 하드웨어 제작 지연으로 소프트웨어 검증 병목 발생
  - MuJoCo 시뮬레이션으로 하드웨어 없이 제어 소프트웨어 시험 환경 구성

### 7.2 한계

- 4축 동시 스톨 시 약 6.3 A (데이터시트 기준)로 5 A 어댑터 용량 초과 가능
- Pico 통신 단절 감지 없음. Pi 또는 제어 프로세스 종료 시 마지막 목표 각도 유지
- 한 손만 추적, 거리 계산은 평균 손 치수 기준
- LED 밝기 고정, 주변 밝기나 손 위치에 따른 조절 없음
- 손이 헤드 카메라 수직 화각 41° 밖으로 빠르게 이동하면 추적 실패, 관절 속도 45 °/s 제한

### 7.3 향후 개선 사항

- 서보 전원 전류 측정 및 어댑터 용량 재검토
- Pico 펌웨어에 통신 단절 감지 및 정지 동작 추가
- 사용자별 손 크기 보정 절차 추가
- 영상 밝기 기반 LED 밝기 연속 조절
- 서보 전원을 단자대로 분리, 브레드보드를 PCB로 교체
- 양손 인식 기반 조명 거리 및 각도 조절 기능 추가

---

## 8. 팀원 및 역할

| 이름 | GitHub | 역할 |
|---|---|---|
| 이동현 | [commast](https://github.com/commast) | 소프트웨어 설계 및 방향성 |
| 이강석 | [rkdtjr](https://github.com/rkdtjr) | 구조물 설계, 시뮬레이터 제작, 모델 후처리 |
| 윤종주 | [YunJJ-kumoh](https://github.com/YunJJ-kumoh) | 전자 및 전기 설계, 소프트웨어 구현 |
| 권재현 | [BamBird](https://github.com/BamBird) | 방향성 기획 및 가설 수립, 조립 |
| 공통 | | 테스트 및 보완, 발표 준비 |

