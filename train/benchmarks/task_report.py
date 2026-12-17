"""Create a local, self-contained report from saved results. No inference."""
import argparse
from base64 import b64encode
from html import escape
import json
from pathlib import Path


def summarize(rows):
    names = list(rows[0]['metrics'])
    result = []
    for group in ('grip', 'partial'):
        cases = [row for row in rows if row['group'] == group]
        for name in names:
            data = [r['metrics'][name] for r in cases]
            result.append(dict(group=group, model=name, n=len(data),
                               score=round(100*sum(d['f1'] for d in data)/len(data), 2),
                               missing=sum(d['missing'] for d in data)))
    return result


def report(out):
    rows = json.loads((out/'scores.json').read_text())
    summary = summarize(rows)
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    titles = {'grip': '물체를 쥔 손', 'partial': '한두 손가락만 남은 손'}
    parts = ['''<!doctype html><html lang="ko"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>손 추적 비교 · HInt VAL</title>
    <style>body{font:16px/1.6 system-ui;color:#152f3c;margin:3% auto;width:95%}
    table{border-collapse:collapse}td,th{padding:6px 16px;text-align:right;border-bottom:1px solid #ccd7dc}
    th{background:#edf4f3}img{width:100%}summary{cursor:pointer;font-weight:600}
    figure{margin:20px 0}figcaption{font-size:14px;color:#345}small{color:#456}</style>
    <h1>손 추적 비교</h1><p>HInt VAL · 640×360 · 후처리 후 최종 추적 결과</p>
    <table><tr><th>장면</th><th>모델</th><th>관절 F1 (%)</th><th>추적 출력 없음</th></tr>''']
    for r in summary:
        print(r)
        parts.append(f"<tr><td>{titles[r['group']]}</td><td>{escape(r['model'])}</td>"
                     f"<td>{r['score']:.2f}</td><td>{r['missing']} / {r['n']}</td></tr>")
    parts.append('''</table><p>MP는 MediaPipe 단독, YOLO+MediaPipe는 YOLO 검출기와 MediaPipe 랜드마크 모델의 조합이다.
    F1은 같은 번호의 관절이 허용 거리 안에 있는 경우만 정답으로 인정한다.
    빠진 관절과 화면에 잘못 추가된 관절 모두 감점한다.
    추적 출력이 없거나 이전 위치만 유지하면 해당 사례는 0점이다.</p>
    <p>물체를 쥔 손은 미리 선정한 사진을 한 장씩 평가했다. 필기구 외 식기 등도 포함한다.
    부분 손은 별도 사진을 점차 확대해 손목 없이 한두 손가락만 남도록 한 뒤 마지막 프레임을 채점했다.
    실제 근거리의 원근 변화와 카메라 지연은 측정하지 않았다.</p>
    <small>공개 데이터 검증용 · 원본과 HInt 정답 다음에 모델별 출력을 표시한다. 숫자는 관절 번호다.</small>''')
    for group, title in titles.items():
        parts.append(f'<details><summary>{title} · 사례 보기</summary>')
        for row in rows:
            if row['group'] == group:
                src = b64encode((out/row['file']).read_bytes()).decode()
                key = escape(row['key'])
                parts.append(f'<figure><figcaption>{key}</figcaption>'
                             f'<img loading="lazy" alt="{key}" src="data:image/jpeg;base64,{src}"></figure>')
        parts.append('</details>')
    (out/'index.html').write_text('\n'.join(parts)+'</html>',encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path, nargs='?', default=Path('results/grip_partial'))
    report(p.parse_args().out)
