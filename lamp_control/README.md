# lamp_control: 손을 보고 자세를 정하는 무영 스탠드 제어 (C)

카메라로 본 손 랜드마크로 4축 스탠드(BASE, ARM, 헤드 피치·요)를 움직인다.
- 핀치한 작업 지점을 화면 중앙에 둔다.
- 손과 적당한 거리를 유지한다.
- 카메라가 손등 뒤에서 내려다보게 되면 옆으로 돌아가서 본다.

설계와 시뮬 결과는 [DESIGN.md](DESIGN.md)에 있다. **아직 MuJoCo 시뮬에서만 확인했고 실물에서는 돌려 보지 않았다.**

```
[Python AI] --손 랜드마크--> [C: 판단, 제어 (Pi 5)] --S,각도--> [Pico] --PWM--> 서보 4개
```

| 시뮬 (헤드 카메라, 영상 아래쪽 = 바깥쪽) | |
|---|---|
| ![가까이 비스듬히 뻗은 손: 바닥이 돌아 옆에서 봄](docs/near_diag.gif) | ![손을 들었다 내림: 팔이 거리를 맞춤](docs/height.gif) |
| 손등 뒤에서 보게 되자 바닥을 돌려 옆에서 봄 | 손을 들었다 내리면 팔이 거리를 맞춤 |

## 동작 원리

### 1. 손에서 값 뽑기
Python이 보낸 손 랜드마크 21점에서 C가 세 가지를 계산한다.

| 값 | 뜻 |
|---|---|
| 작업 지점 | 엄지·검지 끝 가운데에서 손가락 방향으로 조금 앞. 빛을 비출 곳 |
| 손바닥 크기 | 화면에서 손바닥이 보이는 크기. 크면 가깝고 작으면 멀다 |
| 핀치 | 엄지·검지 끝이 가까우면 집은 것 |

### 2. 관절마다 할 일

| 관절 | 역할 | 움직임 |
|---|---|---|
| 헤드 (피치, 요) | 작업 지점을 화면 중앙에 | 빠르게, 매 프레임 |
| 팔 (ARM) | 손과 거리 유지: 손바닥이 너무 크면 올라가고, 너무 작으면 내려감 | 느리게 |
| 바닥 (BASE) | 헤드가 한쪽으로 많이 꺾이면 대신 돌아 줌. 가릴 때는 옆으로 돎 | 느리게, 필요할 때만 |

- 가벼운 헤드(SG90)가 먼저 맞추고 무거운 팔·바닥(MG996R)이 천천히 따라온다.
- 팔·바닥이 움직이면 그만큼 헤드를 반대로 돌려서 조준이 흔들리지 않는다.

### 3. 가림 피하기
- 카메라가 손등 뒤에서 내려다보면 손가락이 작업 지점을 가린다. 이 상황은 관절 각도로 알아낸다.
- 그런 상태로 손이 멈춰 있으면 바닥을 돌려 손 반대쪽 옆에서 비춘다.
- 손이 다시 움직이면 원래 자세로 돌아온다.
- 실물(`light_mode 3`, 14차부터)은 손이 새 자리에 멈추면 받침을 10°씩 옮겨 보며, **검지 뿌리(5)와 새끼 뿌리(17)가 화면에서 일직선으로 겹쳐 보이는 곳**에 머문다(5–17의 좌우 거리 ×1.4 / 손바닥 길이가 가장 작은 곳. 받침은 좌우로만 옮기므로 위아래 차이는 보지 않음). 찾는 동안 팔은 멈춘다. 14차의 손바닥 수직/손 작게는 손바닥·손등 판단이 35번 뒤집히고 넓이가 흔들려 뺐다.
- `light_mode 2`(13차)는 **가림이 최소인 곳을 찾아간다**. 카메라와 LED가 붙어 있어서 화면에서 손에 가려진 곳이 곧 그림자 진 곳이다. 손이 멈춘 채 작업 지점 주변이 가려 있으면 받침을 10°씩 옮겨 보며 가림을 재고, 줄면 계속, 안 줄면 반대쪽을 한 번 시도한 뒤 가장 좋았던 자리에 멈춘다. 첫 방향은 작업 지점 쪽(손끝 쪽 옆)이고, 틀려도 재 보고 돌아선다. 가림이 없으면 움직이지 않는다.
- `light_mode 1`(12차에 써 봄, 지금은 끔)은 **손 벡터에 수직으로 비춘다**: 카메라를 손바닥 → 작업 지점 벡터에 수직인 평면 위에 둔다(거울에 수직으로 비추듯이). 손이 평평하면 바로 위, 손가락을 숙인 만큼(MediaPipe 깊이로 잼) 손끝 쪽으로 간다. 받침으로 좌우만 바꿀 수 있으므로 지금 앞뒤 기울기 그대로 평면과 만나는 좌우 위치를 고른다(최대 40°). 손이 멈췄을 때만, 새 위치가 10° 넘게 다를 때만 옮기고, 도착하면 머문다. 거리는 팔이 손바닥 크기로 따로 맞춘다.

### 4. 상태

```
 IDLE ──핀치──▶ TRACK ──손 놓침──▶ HOLD ──오래 못 찾음──▶ IDLE ──2초──▶ 팔을 들어 넓게 보기
                  ▲                  │
                  └──── 다시 찾음 ───┘
 인식이 끊기면 어디서든 → SAFE (그 자리에 멈춤)
 종료(Ctrl+C) → 홈 자세로 천천히 돌아간 뒤 LED 끔
```

| 상태 | 하는 일 | LED |
|---|---|---|
| TRACK | 손 따라가기 | 밝게 |
| HOLD | 잠깐 그 자리에서 기다림 | 밝게 |
| IDLE | 쉼, 2초 뒤 넓게 보기 | 어둡게 |
| SAFE | 멈춤 | 어둡게 |

### 5. 안전과 지연
- 인식 결과는 늦게 도착한다. 그래서 사진을 찍은 순간의 관절 각도를 기준으로 오차를 계산한다. 이미 움직인 만큼을 또 돌지 않는다.
- 모든 관절은 각도 제한(YunJJ 값)과 속도·가속 제한을 거친 뒤에만 움직인다.

자세한 식과 파라미터는 [DESIGN.md](DESIGN.md) 4장.

## Raspberry Pi 5

```bash
cd pi
make pi              # wiringPi 필요. build/lamp_ctrl
make test            # 단위 시험 (하드웨어 불필요)
./build/lamp_ctrl -d /dev/ttyACM0 -p params_real.txt -l log.csv
./build/lamp_ctrl -C -d /dev/ttyACM0 -p params_real.txt   # 방향 부호 보정 (손 추적 창을 먼저 띄움)
```

- **방향 부호 보정(`-C`)**: 손을 화면 가운데 책상 위에 펴서 가만히 두면, 헤드 회전·헤드 기울기·받침·팔을 하나씩 6~8° 움직였다 돌아오며 화면 속 손바닥이 밀리는 방향을 잰다. 결과를 `yaw_sign +1`처럼 파라미터 파일 형식으로 찍고, 지금 설정과 다르면 `# 지금 설정과 다름!`을 붙인다. 파일은 바꾸지 않는다. 약 30초 걸리고, 끝나면 홈으로 돌아간다. 손을 놓치면 실패로 끝난다.

- `params_real.txt`: 실물 스탠드 보정값(첫 실물 시험 로그에서 정함). 팔 방향(`arm_up_sign -1`), 팔이 카메라 기울기에 주는 영향(`mid_follow_sign -1`, `ka 0.9`), 서보 지연(`servo_lag_ms 100`, 오버슈트 방지), 팔 기구 끝 여유(`min1 40`), 가까이서 손이 갑자기 작게 잡힐 때 팔을 내리지 않기(`shrink_ratio 0.55`), 옆에서 보기를 크고 덜 풀리게(`side_deg 40`, `side_release_deg 20`), 손이 작다고 팔을 끝까지 숙이지 않기(`k_dist_in 25`, `approach_max_deg 30`, `approach_check_deg 10`, `approach_min_gain 1.05`), 그래도 안 커지면 받침을 손 쪽으로 돌리면서 계속 숙이기(`approach_turn 1`), 벗어난 거리를 빨리 알아채기(`dist_confirm 4`), 옆에서 보기를 더 쉽게(`behind_deg 15`, `occ_trigger 0.15`, `occ_confirm 6`), 빠르게 뺀 손을 잘못 잡은 손으로 보는 잠금은 2초까지만(`shrink_lock_ms 2000`), 작업 지점을 화면 중심에 두고(`target_mode 0`), 작업 영역이 손에 덮이면 덮인 쪽의 반대로 한 번에 옮김(`light_mode 4`), 시작할 때 2초 홈, 모터가 안 따라오면 멈춤(FAULT), 자리를 잡으면 받침은 머물고 헤드만 따라가기(`yaw_db_deg 15`). 속도 제한은 기본값. 시뮬레이션은 기본값을 쓴다.

- Pico 펌웨어는 YunJJ의 `shadowless_light/shadowless_pico/shadowless_pico.ino`를 그대로 쓴다(`S,`/`L,` 형식 같음).
- `params.txt`: 한 줄에 `이름 값`. `#` 뒤는 주석. 이름은 `pi/params.c` 참고.
  ```
  yaw_sign -1      # 실물에서 반대로 돌면
  vmax0 15         # 처음에는 느리게
  vmax1 15
  require_pinch 1  # 핀치할 때만 따라감 (기본)
  ```
- `make pi-dry`: wiringPi 없이 빌드해서 Pico로 보낼 줄을 화면에 찍는다.
- Ctrl+C로 끝내면 홈으로 천천히 돌아간 뒤 LED를 끈다.

## AI 쪽 (Python)

`ai_bridge/send.py`의 `VisionSender` 하나만 쓴다. 판단은 C가 한다.

```python
from send import VisionSender, from_mediapipe
tx = VisionSender()
t_cap = time.monotonic()                     # 프레임을 찍은 순간
result = landmarker.detect(...)              # 어떤 손 모델이든
tx.send(t_cap, w, h, from_mediapipe(result, w, h))   # 손이 없어도 매 프레임
```

- 좌표는 **좌우 반전하지 않은** 원본 영상 픽셀이다. 화면 밖 점도 모델 추정값을 그대로 보낸다.
- 손 일부만 보여도 검출하는 모델이면 그대로 쓴다. MediaPipe처럼 손목이 보여야 하는 모델이면 `aim_blend 0.35`를 권장한다(DESIGN.md 8장).

## 시뮬 (PC)

[Embedded_MuJoCo](https://github.com/rkdtjr/Embedded_MuJoCo) 저장소와 그 가상환경(mujoco, numpy, Pillow)이 필요하다.

```bash
cd pi && make sim                            # Windows MinGW면 build/lamp_sim.exe
cd ../sim
python bridge.py --mujoco <Embedded_MuJoCo 경로> --exe ../pi/build/lamp_sim --scenario all --perc partial
python bridge.py ... --scenario near_diag --gif          # 카메라 화면 GIF
python bridge.py ... --set aim_blend=0.35 --perc mediapipe --tag _mp
```

- `--perc`: `ideal`, `partial`(손 일부만 보여도 검출, 화면 밖 점 오차 큼), `mediapipe`(손목이 보여야 검출).
- `--set 이름=값`: C 파라미터 덮어쓰기. `--mode palm`이면 손바닥 중심 추종.
- 결과: `sim/out/<시나리오>_<모드><tag>.csv`(주기별), `summary_*.json`(지표).
