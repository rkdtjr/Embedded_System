"""Summarize numeric replay output. Each step joins consecutive detections only."""
import json
from pathlib import Path
import sys
import numpy as np


def summary(folder):
    for p in sorted(folder.glob('*.json')):
        r=json.loads(p.read_text())
        print(r['pose'],r['detected'],r['frames'],'side / dt / center / size / angle',
              np.round([r[x] for x in ['side_px','interval_ms','center_rms_px','side_rms_px','angle_rms_deg']],2))
        for key in ['live','fixed_box','fixed_angle','fixed_both']:
            m=r[key]
            print(key,'tip RMS, p95, pinch gap RMS, thumb %, index %, thumb vis, index vis',
                  np.round([m['tip_rms_px'],m['tip_p95_px'],m['pinch_distance_rms_px'],
                            m['joint_rms_pct'][4],m['joint_rms_pct'][8],*m['visible_fraction']],2))
        t=r['live']['trace']
        idx=np.searchsorted(t['frame'],t['pair_end'])
        step=np.array(t['tip_step_px'])
        for j in [0,1]:
            fast=step[:,j]>=np.percentile(step[:,j],90)
            for field in ['entropy_bits','secondary_ratio','peak_gap_bins']:
                v=np.array(t[field])[idx,j].max(1)
                print(j,field,'median normal vs high step',np.round([np.median(v[~fast]) if (~fast).any() else 0,np.median(v[fast])],3))
        print('perturbed still', [round(r['synthetic'].get(k,{}).get('tip_rms_px',-1),2)
                                 for k in ['live','fixed_box','fixed_angle','fixed_both']])


if __name__=='__main__':
    summary(Path(sys.argv[1]) if len(sys.argv)>1 else max(Path('results/jitter').glob('20*')))
