# 손 추적 벤치마크 (`task_pair`)

HInt VAL 80건(물체 쥔 손 40건 + 부분 손 40건)에서 1·2단계 조합을 동일한 640×360, 검출 기준 0.30, 15Hz 가상 시간으로 비교한다.

```bash
PYTHONPATH=src:. .venv/bin/python -m benchmarks.task_pair \
  --models MP Hybrid A0 A2 path/to/best.onnx path/to/best_3d.onnx \
  --out results/joint_1216/task_pair
```

결과는 출력 폴더의 `summary.json`, `scores.json`, `index.html`에 저장된다.
