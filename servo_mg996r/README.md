# MG996R 서보모터 제어 (Raspberry Pi 5 → Pico → 서보)

Raspberry Pi 5에서 wiringPi로 각도/속도 명령을 보내면, Raspberry Pi Pico가 GP2에서 PWM을 만들어 MG996R 서보를 천천히 움직인다.

```
[Raspberry Pi 5]                    [Pico]                          [MG996R]
 ./servo 120 30                      main.py (전원 켜지면 자동 실행)
      │  USB 시리얼 (/dev/ttyACM0)         │
      ├──── "120 30\n" ─────────────────→ │ 목표=120°, 속도=30°/s
      │ ←─────── "OK 120.0 30.0" ───────── │
   프로그램 종료                           │ 20ms마다 조금씩 이동 ──→ GP2 (PWM 50Hz)
                                          │ 도착하면 위치 유지
```

- **Raspberry Pi 5** (`rpi/servo.c`): wiringPi의 시리얼 함수(`wiringSerial.h`)로 명령만 보낸다. GPIO는 사용하지 않는다.
- **Pico** (`pico/main.py`): 실제 PWM 생성. 현재 각도를 기억하고 목표 각도까지 지정한 속도로 이동한다.

## 폴더 구성

```
servo_mg996r/
├── pico/
│   └── main.py      # Pico 펌웨어 (MicroPython)
└── rpi/
    ├── servo.c      # Raspberry Pi 5 제어 프로그램 (wiringPi)
    └── Makefile
```

## 배선

| 서보 선 | 연결 |
|---|---|
| 주황 (신호) | Pico GP2 (물리 핀 4) |
| 빨강 (+) | 외부 5~6V 전원 |
| 갈색 (GND) | 외부 전원 GND + Pico GND (공통 접지) |

Pico ↔ Raspberry Pi 5는 USB 케이블로 연결한다.

> MG996R은 최대 2A 이상 흐르므로 Pico VBUS나 Raspberry Pi 5V 핀에서 전원을 받지 말 것. 전압 강하로 보드가 리셋될 수 있다.

## 설치

### 1. wiringPi (Raspberry Pi 5는 3.x 이상 필요)

```bash
sudo apt install git build-essential
git clone https://github.com/WiringPi/WiringPi.git
cd WiringPi
./build debian
mv debian-template/wiringpi_*.deb .
sudo apt install ./wiringpi_*.deb
gpio -v
```

시리얼 포트 권한 (한 번만, 재로그인 후 적용):

```bash
sudo usermod -aG dialout $USER
```

### 2. Pico에 펌웨어 올리기

Pico에 MicroPython이 설치되어 있어야 한다.

```bash
python3 -m venv venv
./venv/bin/pip install mpremote
./venv/bin/mpremote connect /dev/ttyACM0 fs cp pico/main.py :main.py + reset
```

Thonny로 `main.py`를 Pico에 저장해도 된다. 업로드 후에는 Thonny/mpremote를 닫아야 포트를 사용할 수 있다.

### 3. 빌드

```bash
cd rpi
make
```

## 사용법

```bash
./servo 120        # 120°로 이동 (기본 60°/s)
./servo 120 20     # 120°로 20°/s로 이동
./servo            # 0→90→180→90 반복 (60°/s), Ctrl+C로 종료
./servo - 20       # 반복을 20°/s로
```

C 프로그램 없이도 시리얼로 문자열만 보내면 동작한다.

```bash
echo "45 20" > /dev/ttyACM0
```

## 통신 규칙

| 방향 | 형식 | 예 |
|---|---|---|
| Pi → Pico | `각도 [속도]\n` | `120 30\n`, `90\n` (속도 생략 시 60°/s) |
| Pico → Pi | `OK 각도 속도` / `ERR 입력` | `OK 120.0 30.0` |

- 각도 범위 0~180, 속도 범위 1~600°/s (범위를 벗어나면 Pico가 잘라냄)
- 이동 중에 새 명령이 오면 즉시 새 목표로 방향을 바꾼다.

## 설정값

| 파일 | 변수 | 기본값 | 설명 |
|---|---|---|---|
| `pico/main.py` | `MIN_US`, `MAX_US` | 500, 2500 | 0°/180° 펄스 폭 (µs). 끝에서 떨리면 600/2400으로 |
| `pico/main.py` | `DEFAULT_SPEED` | 60 | 속도 생략 시 기본 속도 (°/s) |
| `pico/main.py` | `STEP_MS` | 20 | 각도 갱신 주기 (ms) |
| `rpi/servo.c` | `DEV` | `/dev/ttyACM0` | Pico 시리얼 포트 |
| `rpi/servo.c` | `DEFAULT_SPEED` | 60 | `main.py`와 같은 값으로 맞출 것 |

## 참고

- 속도 참고: 60°/s → 0°→180° 3초, 20°/s → 9초. 속도 조절 없이 보내면 MG996R 최대 속도(약 300~350°/s)로 움직인다.
- Pico 전원을 켜면 처음에는 90°로 바로 이동한다 (켤 때는 현재 위치를 알 수 없음).
- Raspberry Pi 프로그램이 끝나도 Pico가 PWM을 계속 내보내므로 서보는 마지막 위치를 유지한다.

## 문제 해결

| 증상 | 확인할 것 |
|---|---|
| `serialOpen: Permission denied` | `dialout` 그룹 추가 후 재로그인 |
| `serialOpen: No such file` | `ls /dev/ttyACM*`로 포트 이름 확인 후 `DEV` 수정 |
| `serialOpen: Device or resource busy` | Thonny/mpremote 종료 |
| `OK`는 오는데 서보가 안 움직임 | 외부 전원, 공통 GND |
| 끝 각도에서 "지잉" 소리 | `MIN_US`/`MAX_US` 범위 줄이기 |
