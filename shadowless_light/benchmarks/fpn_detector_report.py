"""Run after benchmarks.fpn_detectors."""
import json
from pathlib import Path

root = Path('results/fpn_detectors')
names = ['original','background','cropfix','MP']
titles = ['기존 YOLO','배경 추가','크롭 수정','MediaPipe']
rows = [
    ('편 손','pose/extended'),('접은 손','pose/folded'),('복합 자세','pose/mixed'),
    ('근접 55%','close/0.55'),('근접 40%','close/0.4'),('근접 25%','close/0.25'),
    ('경계 20%','edge/0.2'),('경계 35%','edge/0.35'),('경계 50%','edge/0.5'),('경계 65%','edge/0.65'),
    ('FreiHAND 1','background/hom'),('FreiHAND 2','background/sample'),('FreiHAND 3','background/auto'),
    ('HInt New Days','newdays/frame/all'),('HInt EPIC','epick/frame/all')]


def load(name, test):
    folder = Path('results/aligned') if name=='MP' else root
    return json.loads((folder/f'{name}_{test}.json').read_text())['scores']


def main():
    data = [dict(load(n,'public'),**load(n,'hint')) for n in names]
    checks = [load(n,'boundary') for n in names[:3]]
    lines = ['# 검출기별 손 자세 성능','',
        'A 모델의 방향 정렬과 FPN SimCC 192를 고정하고 YOLO 256 검출기만 교체했다. MediaPipe는 독립 실행한 기존 결과다. 모든 점수는 정지 이미지 기준이다.',
        '', '## 손끝 PCK@0.05 (%)', '',
        '원본 손 상자 긴 변의 5% 이내를 정답으로 집계했다. 미검출은 오답이다. 근접은 원본 폭과 높이에 대한 크롭 비율이며 경계는 손 상자의 잘림 비율이다. 실제 근거리 원근 왜곡은 측정하지 않는다.']
    for mode in ['tips','coverage']:
        if mode=='coverage':
            lines.extend(['','## 예측이 나온 프레임 수','',
                          'HInt VAL은 정답 상자와 IoU 0.3 이상인 검출만 인정했다. 그 외 조건에서는 가장 높은 점수의 검출을 사용했다.'])
        lines.extend(['','| 조건 | 표본 | '+' | '.join(titles)+' |','|---|---:|---:|---:|---:|---:|'])
        for label,key in rows:
            frames = {s[key]['frames'] for s in data}
            assert len(frames)==1
            vals = [str(s[key]['with_prediction']) if mode=='coverage' else
                    f"{100*s[key]['tips']['pck'][0]:.1f}" for s in data]
            lines.append(f'| {label} | {frames.pop()} | ' + ' | '.join(vals)+' |')
        if mode=='tips':
            vals = [f"{100*s['edge/0.65']['outside']['pck'][0]:.1f}" for s in data]
            lines.append('| 경계 65%에서 화면 밖 전체 관절 | 120 | '+' | '.join(vals)+' |')
    lines.extend(['','## 배경 후보에서 손이 검출된 횟수','',
                  '정답 상자 외곽에서 잘라낸 영역에 손 일부가 남았을 수 있어 실제 빈 화면의 오검출률로 해석할 수 없다.',''])
    for title,check in zip(titles,checks):
        lines.append(f"- {title} {check['background_detections']}/{check['background_candidates']}")
    (root/'comparison.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
