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

## Raspberry Pi 5

```bash
cd pi
make pi              # wiringPi 필요. build/lamp_ctrl
make test            # 단위 시험 (하드웨어 불필요)
./build/lamp_ctrl -d /dev/ttyACM0 -p params.txt -l log.csv
```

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
