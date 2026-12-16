"""Aggregate the mirrored three-config profile_live_fpn --public --compare run."""
from pathlib import Path
import numpy as np

if __name__ == '__main__':
    rows=[]
    for i,name in enumerate(['YOLO 6 + ORT 4', 'YOLO 2 + ORT 2', 'YOLO 2 + NCNN 4']):
        a=np.concatenate([np.genfromtxt(f'results/paced_pair_{j}.csv',names=True,delimiter=',')
                          for j in (i,5-i)])
        print(name,len(a),np.unique(a['hands'],return_counts=True))
        stats=[1000/a['cycle'].mean()]
        for field in ('age','yolo','pose','inference','result','preview'):
            stats.extend(np.percentile(a[field],[50,95]))
        rows.append('| '+name+' | '+' | '.join(f'{x:.1f}' for x in stats)+' |')
    header=['FPS']+[f'{k} {p}' for k in ['수신','검출','자세','추론','좌표','GUI'] for p in ['P50','P95']]
    text=['# FPN 192 CPU 비교','',
          'WSL 웹캠 수신 직후 공개 손 이미지 30장을 반복 입력했다. 좌표와 GUI 지연은 웹캠 드라이버 시각부터 계산한 대체 입력 실험값이다. 실제 손의 움직임과 모니터 출력 지연은 포함하지 않는다. FPS 외 단위는 ms다.',
          '', '| 설정 | '+' | '.join(header)+' |','|---|'+'---:|'*len(header),*rows]
    print(*rows,sep='\n')
    Path('results/paced_report.md').write_text('\n'.join(text)+'\n')
