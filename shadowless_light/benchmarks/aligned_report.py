"""Build the common comparison table after each evaluation finishes."""
import json
from pathlib import Path

ROOT = Path('results/aligned')


def main():
    lines = ['# 손 자세 모델 비교', '',
             '미검출을 포함한 손끝 PCK@0.05(%)를 표시한다. 화면 밖은 손끝을 포함한 모든 잘린 관절이다. HInt는 VAL에서 출처별 300장을 추출한 결과다. 빈 칸은 평가 대기 중이다.',
             '', '| 모델 | New Days | EPIC | 복합 자세 | 근접 25% | 가장자리 65% | 화면 밖 65% |',
             '|---|---:|---:|---:|---:|---:|---:|']
    isolated = []
    for name in ['A','MP','B','C','D','E','F']:
        def read(label):
            path = ROOT/f'{name}_{label}.json'
            if not path.exists(): return {}
            return json.loads(path.read_text())['scores']
        public,hint = read('public'),read('hint')
        if not (public or hint) and name in ['E','F']: continue
        def fmt(scores,k,field='tips'):
            if k not in scores or not scores[k][field]['n']: return ''
            return f"{scores[k][field]['pck'][0]*100:.2f}"
        values = [fmt(hint,k+'/frame/all') for k in ('newdays','epick')]
        values += [fmt(public,k) for k in ('pose/mixed','close/0.25','edge/0.65')]
        values.append(fmt(public,'edge/0.65','outside'))
        lines.append('| '+' | '.join([name]+values)+' |')
        if name!='MP':
            row = [fmt(hint,k+'/gt_region/'+g) for k in ('newdays','epick') for g in ('all','occluded')]
            isolated.append('| '+' | '.join([name]+row)+' |')
    lines += ['', '## 정답 영역을 제공한 관절 추정', '',
              'B·C·D는 정답 손목과 중지 뿌리 방향까지 제공한다. 위의 전체 프레임 결과에서는 YOLO의 예측 방향만 사용한다. MediaPipe 전체 그래프는 정답 영역에서도 검출을 거치므로 아래 비교에서 제외한다.', '',
              '| 모델 | New Days | 가린 손끝 | EPIC | 가린 손끝 |','|---|---:|---:|---:|---:|',*isolated]
    (ROOT/'comparison.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
