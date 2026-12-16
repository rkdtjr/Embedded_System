# hand_tracking: 가까이 와도 놓치지 않는 손 추적 (Python AI 쪽)

카메라 영상에서 손 랜드마크 21점을 찾아 [lamp_control](../lamp_control/)의 C 제어기로 보낸다.
스탠드 카메라는 화각이 좁아서 손이 가까이 오면 화면 밖으로 잘린다. MediaPipe를 그대로 쓰면 이때 손을 놓쳐서,
**놓치는 구간을 줄이고 떨림을 줄이는 데** 초점을 맞췄다.

```
카메라 ─▶ [추적기: MediaPipe 랜드마크 + 6점 모델] ─▶ [출력 다듬기] ─▶ send.py ─▶ C 제어기 (lamp_control)
```

**아직 노트북 웹캠 영상으로만 시험했다. 스탠드 카메라(위에서 내려다보는 시점)와 Pi 5 속도는 확인하지 않았다.**

## 빠른 시작

```
python -m venv .venv
.venv\Scripts\activate            (Pi/리눅스: source .venv/bin/activate)
pip install -r requirements.txt
python fetch_models.py            # 팀 릴리즈 모델 받기 (약 38MB, models/release/)
```

**기본 추적기는 `roi`(MediaPipe 랜드마크로 따라가기, 손바닥 검출 건너뛰기)다.** 팀 릴리즈 [`webcam-hand-tracking-v1.0`](https://github.com/rkdtjr/Embedded_System/releases/tag/webcam-hand-tracking-v1.0) 모델은 `--tracker fpn`(`yolo_fpn.py`)으로 쓴다. 실물 6차 시험에서 이 모델로 조준점이 화면 밖으로 나가며 헤드가 한계까지 간 일이 있어 기본에서 뺐다(원인 확인 중).
YOLO11n-pose 256(NCNN)으로 손을 찾고, 손목 -> 중지 뿌리가 위를 향하게 돌려 자른 192 영상에서 FPN SimCC(ONNX)가 21점을 낸다.
YunJJ의 `shadowless_light` 코드와 같은 계산이지만 검출기를 `ncnn` 패키지로 바로 돌려 PyTorch가 필요 없다. 손은 하나만 쓴다(직전 손과 가장 가까운 손).
출력 다듬기(`postproc.py`)는 그대로 쓴다. 이 모델은 깊이(z)를 내지 않아서 3D 뼈 길이 검사만 건너뛴다.
손이 화면을 가득 채울 만큼 가까우면 검출기가 손을 못 찾는 경우가 있다(저장해 둔 근접 사진에서 확인). 그때는 `--tracker hybrid`가 낫다.

아래 모델은 `models/`에 들어 있다 (합계 약 22MB). `hybrid`, `roi`, `kp6`, `mediapipe` 추적기에서 쓴다.

| 파일 | 내용 |
|---|---|
| `hand_landmarker.task` | [MediaPipe 공식 손 모델](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task) (Apache 2.0) |
| `kp6v4.onnx`, `kp6v4.json` | 직접 학습한 6점 모델 (아래 "6점 모델 학습", HaGRID CC BY-SA 4.0로 학습) |

Raspberry Pi OS에서는 Pi 카메라 라이브러리를 쓰려고 `python3 -m venv --system-site-packages .venv`로 만든다.
MediaPipe가 `opencv-contrib-python`을 같이 설치하므로 `opencv-python`을 따로 깔지 않는다(두 벌이면 충돌).

```
python run_camera.py --source 0 --show --mirror --no-send    # PC 웹캠으로 보기
python run_camera.py                                         # Pi: Pi 카메라 -> C 제어기로 전송
```

화면 키: `1` MediaPipe, `2` 검출 건너뛰기(기본), `3` 6점 모델만, `4` MediaPipe + 6점 넘겨받기, `5` 팀 릴리즈 모델, `p` 손 있음 기준 바꾸기, `q` 종료.
화면 위 글자에 `hold`가 뜨면 직전 값으로 메우는 중이고, `coarse`가 뜨면 6점 모델의 대략값이다.

## 동작 원리

### 1. 추적: 한 번 찾은 손은 손바닥 검출 없이 따라간다
MediaPipe는 매번 **손바닥 검출기**로 손을 찾은 뒤 그 영역에서 21점을 뽑는다.
손이 가까워져 손바닥이 잘리면 이 첫 단계부터 실패한다. 그래서 순서를 바꿨다.

| 단계 | 하는 일 | 언제 |
|---|---|---|
| 처음 찾기 | MediaPipe 손바닥 검출기로 손 위치를 잡음 | 손이 없을 때 |
| 따라가기 | 직전 21점으로 영역을 정해 **랜드마크 모델만** 돌림 (손바닥 검출 건너뜀) | 매 프레임 |
| 주변 다시 보기 | 놓치면 직전 영역을 키우거나(손이 커짐) 화면 가운데로 옮겨(가장자리로 나감) 다시 봄 | 따라가기 실패 시 |
| 6점 모델 넘겨받기 | 그래도 놓치면 직접 학습한 6점 모델이 대략 위치를 냄. 다음 프레임에 MediaPipe가 그 위치에서 다시 잡음 | 위 둘 다 실패 시 |
| 넓게 찾기 | 손바닥 검출기도 실패하면 6점 모델로 화면 큰 영역 몇 곳을 훑음. 이어지는 2프레임에서도 손이 확실할 때만 인정 | 손이 없을 때 |

**6점 모델(kp6)**: C 제어에 필요한 손목(0), 엄지 끝(4), 검지 뿌리(5), 검지 끝(8), 중지 뿌리(9), 새끼 뿌리(17)만 예측한다.
손이 잘려 화면 밖에 있는 점도 예측하도록 공개 데이터(HaGRID)를 일부러 확대하고 잘라서 학습했다.
나머지 15점은 평균 손 모양을 6점에 맞춰 채운다. 그래서 손가락 선이 실제 손가락과 어긋나 보일 수 있다.

### 2. 출력 다듬기 (`postproc.py`)
| 단계 | 하는 일 |
|---|---|
| 이상한 뼈대 거르기 | 3D 뼈 길이 비율이 그 손의 평소 값과 크게 다르면 버림 (가까이서 MediaPipe가 자신 있게 틀리는 경우) |
| 짧은 끊김 메우기 | 5프레임(약 0.17초)까지는 직전 값을 내보냄 (`hold` 표시) |
| 떨림 필터 | One Euro 필터. 멈춰 있으면 강하게, 움직이면 약하게 걸어 늦음을 줄임 |

### 3. C 제어기로 보내기
`lamp_control/ai_bridge/send.py`의 `VisionSender`로 매 프레임 보낸다 (형식은 그 파일 설명 참고).
좌표는 화면 표시용 좌우 반전 **전** 원본 영상 기준이다.
`hold`/`coarse` 표시는 아직 C 쪽으로 보내지 않는다 (다음 할 일).

## 결과

노트북 웹캠으로 찍은 영상 3개 기준이다. 정답 라벨이 없어서 **작업 지점 정확도**는
MediaPipe가 손 전체를 보고 찾은 프레임을 기준으로 잰 차이다(손바닥 크기 대비, 작을수록 좋음).

| 영상 | 지표 | MediaPipe | 검출 건너뛰기만 | **추천 설정** |
|---|---|---|---|---|
| 책상 내려다보며 다가가기 (30초) | 찾은 비율 | 83% | 85% | **93%** |
| | 끊김 | 14회 | 9회 | **4회** |
| | 검지 끝 떨림 | 7.4px | 8.6px | **6.1px** (늦음 약 5px) |
| | 작업 지점 정확도 | 기준 | 0.011 | **0.011** |
| 손가락만 화면 가득 (10초) | 찾은 비율 | 12% | 16% | **37%** |
| 정면에서 손 움직이기 (30초) | 찾은 비율 | 89% | 92% | **95%** |
| | 끊김 | 13회 | 3회 | **4회** |
| | 검지 끝 떨림 | 12.2px | 12.3px | **8.4px** |

공개 데이터로 만든 합성 영상(손이 점점 다가와 손바닥이 화면보다 커짐)에서는:

| | 전체 찾은 비율 | 손바닥이 화면보다 클 때 | 손이 없는데 "있음" |
|---|---|---|---|
| MediaPipe | 47% | 10% | 0% |
| 6점 모델 v4 | 87% | 58% | 2% |

### 해 봤지만 안 된 것
- **6점 모델만 쓰기**: 합성 영상에서는 좋았지만 실제 영상에서는 작업 지점이 MediaPipe와 손바닥의 약 27%(약 2cm) 어긋나고 떨림이 4배였다.
  학습 데이터(HaGRID)가 카메라를 향해 손짓하는 사진이라, 책상 위에서 힘을 뺀 손과 모양이 다르기 때문이다.
  그래서 6점 모델은 **놓친 구간을 잇는 용도**로만 쓴다.
- **회전 증강(v4)**: 손가락이 옆을 향할 때 놓치는 문제로 넣었지만 실제 영상에서 찾는 비율은 오르지 않았다. 오검출은 줄었다(v3 7% → v4 2%).
- **2D 뼈 길이로 거르기**: 손을 옆으로 세운 정상 프레임까지 버려서 3D로 바꿨다.

## 파일

| 파일 | 내용 |
|---|---|
| `run_camera.py` | 카메라 → 추적 → 다듬기 → C로 전송. 화면 보기, 녹화(`--record`) |
| `hand_tracker.py` | 추적기 (MediaPipe 그대로 / 검출 건너뛰기 / 6점 모델 / 넘겨받기) |
| `yolo_fpn.py`, `fetch_models.py` | 팀 릴리즈 모델 추적기(`--tracker fpn`), 모델 받기 |
| `kp6_model.py` | 6점 모델 실행 (ONNX) |
| `postproc.py`, `smoothing.py` | 출력 다듬기, One Euro 필터 |
| `record_set.py` | 안내 화면을 따라 시험 영상 8개 녹화 |
| `record_clip.py` | 영상 하나 녹화 (Pi 카메라 또는 웹캠) |
| `test_clip.py` | 녹화 영상으로 추적기 비교 (찾은 비율, 끊김, 떨림, 정확도, 비교 그림) |
| `eval_post.py` | 출력 다듬기 설정 비교 |
| `test_snaps.py` | 저장한 화면 사진으로 처음 찾기 비교 |
| `eval_crop.py` | 공개 데이터로 만든 합성 영상 평가 |
| `fetch_hagrid.py`, `add_boxes.py`, `kp6_data.py`, `train_kp6.py` | 6점 모델 학습 |

## 녹화 영상으로 평가하기

```
python record_set.py --source 0                     # 안내 따라 녹화 -> clips/
python test_clip.py clips/approach_up_01.mp4 --kp6 --fallback models/kp6v4.onnx
python test_clip.py clips/approach_up_01.mp4 --rotate 180 ...   # 손목이 영상 위쪽이면 뒤집어서 스탠드 방향으로
```
결과는 `clips_eval/<영상>/`에 `summary.txt`, `timeline.png`(프레임별 찾음/놓침), `sheet.jpg`(비교 그림)로 나온다.
녹화 영상에는 얼굴이 나올 수 있으니 저장소에 올리지 않는다(`.gitignore`).

## 6점 모델 학습 (GPU PC)

HaGRID v2(CC BY-SA 4.0)에서 필요한 사진만 원격 zip에서 골라 받는다 (약 3,700장, 5.3GB).

```
pip install torch torchvision onnx onnxruntime remotezip
python fetch_hagrid.py --classes ok:450 thumb_index:400 thumb_index2:300 one:400 palm:300 grabbing:250 three:150 peace:150 four:300 stop:300 two_up:200 three2:200 rock:200 holy:200
python add_boxes.py                 # 사진 속 모든 손 상자 추가 (손 없는 영역 뽑기용)
python train_kp6.py --epochs 24 --repeats 3 --batch 128 --workers 10 --rot-sd 30 --rot-wide 0.35 --far-neg 0.12 --out models/kp6v4
```
RTX 3060 Ti에서 epoch당 약 87초, 전체 약 35분.

학습 데이터는 사진을 스탠드 카메라처럼 돌리고(손목이 영상 아래) 확대해 만든다. 섞는 예시는 다음과 같다.
- 손 일부가 화면 밖으로 잘린 장면
- 손에서 먼 배경, 손목 아래 팔
- 원본 사진의 얼굴·몸·옷 ("손 없음")
- 손이 화면 경계에 걸려 거의 안 보이는 장면

## 다음 할 일
1. 스탠드 카메라를 실제로 달고(위에서 내려다보기) 녹화해서 평가
2. Pi 5에서 속도 측정 (노트북은 프레임당 약 10ms)
3. `hold`/`coarse` 표시를 C로 보내기: 대략값이면 거리 판단에만, 직전 값이면 새로 움직이지 않게
4. 책상 위 손 영상으로 6점 모델 다시 학습 (MediaPipe로 자동 라벨 → 확대·자르기)
