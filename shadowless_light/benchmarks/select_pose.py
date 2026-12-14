"""Choose architecture by equal-source HInt VAL full-frame fingertip PCK@.05."""
import json
from pathlib import Path

root = Path('results/aligned')


def choose(names):
    scores = {}
    for name in names:
        report = json.loads((root/f'{name}_hint.json').read_text())
        if report['settings']['split']!='VAL' or report['settings']['limit']!=300:
            raise ValueError('Expected 300 validation images per source')
        scores[name] = sum(report['scores'][s+'/frame/all']['tips']['pck'][0]
                           for s in ('newdays','epick'))/2
    return max(scores,key=scores.get)


if __name__=='__main__':
    print(choose('ABCD'))
