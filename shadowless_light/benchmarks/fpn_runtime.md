# FPN 192 웹캠 실행

프로젝트 루트에서 WSL에 연결된 웹캠을 사용한다. 아래 명령은 Crop 수정 YOLO 256, 정렬한 FPN 192, 회전각 안정화를 사용한다. 관절과 목표 지점 필터, 검출 실패 시 추적은 끈다.

```bash
bash benchmarks/demo_fpn.sh
bash benchmarks/demo_fpn.sh cropfix ncnn
```

첫 명령은 YOLO와 ONNX Runtime에 각각 2스레드를 사용한다. 둘째 명령은 YOLO 2스레드와 NCNN 자세 모델 4스레드를 사용한다. R은 회전 안정화, F는 관절과 목표 지점 필터, Q는 종료다. 이 설정은 WSL에서 측정한 값이다.

웹캠은 별도 스레드가 최대 한 프레임만 대기시킨다. 먼저 들어온 미처리 프레임은 교체한다. 기존 동기 방식은 런타임의 `--sync-webcam`으로 선택한다. 동영상 파일은 순서대로 읽는다. 기본 런타임에서 `--yolo-threads`는 NCNN CPU 검출기에, `--pose-threads`는 2단계 자세 모델에 적용된다.

## 변환 및 측정

```bash
bash benchmarks/convert_fpn.sh
.venv/bin/python -m benchmarks.tune_fpn
.venv/bin/python -m benchmarks.tune_pair
.venv/bin/python -m benchmarks.profile_live_fpn --public --compare --count 90
.venv/bin/python -m benchmarks.report_paced
```

변환은 FPN 192 ONNX를 FP32로 내보낸다. 측정은 순서대로 각각 실행한다. 공개 사진 비교에서는 카메라 수신 직후 입력을 메모리에 준비한 손 사진으로 교체한다. 결과는 `results/paced_report.md`에 기록한다. 실제 손 동작의 지연이나 모니터 자체의 표시 시간은 측정하지 않는다.

실제 웹캠에서 손을 보여주면서 한 번 측정하려면 다음을 실행한다. 프레임은 저장하지 않는다.

```bash
.venv/bin/python -m benchmarks.profile_live_fpn --latest --yolo-threads 2 --pose-threads 2 --out results/webcam_tuned.csv
```
