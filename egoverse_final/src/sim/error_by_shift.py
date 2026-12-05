"""Summarize all-trial success and placement precision by bin movement size."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
ARMS={'frozen':'Original goal','smooth_correction':'Supplied goal + smooth shift',
      'vision_smooth':'Camera goal + smooth shift','vision_prefix':'Camera goal + learned continuation'}
COLORS=['#777e84','#723d8d','#137f77','#b55a25']


def summarize():
    sim=ROOT/'results/sim/test'
    verified=json.loads((sim/'analysis.json').read_text())
    assert verified['checks_passed']
    scenes=np.load(ROOT/'results/sim/inputs/test.npz',allow_pickle=False)
    magnitude=np.rint(scenes['shift_magnitudes']*100).astype(int)
    records=[]
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.6))
    for (arm,label),c in zip(ARMS.items(),COLORS):
        success=[]
        mean_error=[]
        for level in [8,12,16]:
            ids=np.flatnonzero(magnitude==level)
            rows=[json.loads((sim/arm/f'trial_{i:03d}_result.json').read_text()) for i in ids]
            assert len(rows)==20
            n_success=sum(r['success'] for r in rows)
            errors=1000*np.asarray([r['destination_error_m'] for r in rows])
            success.append(n_success/20*100);mean_error.append(errors.mean())
            records.append({'method':arm,'shift_cm':level,'scenes':20,'successes':n_success,
                            'mean_error_mm':float(errors.mean()),'median_error_mm':float(np.median(errors))})
        axes[0].plot([8,12,16],success,'o-',lw=1.5,ms=4,color=c,label=label)
        axes[1].plot([8,12,16],mean_error,'o-',lw=1.5,ms=4,color=c,label=label)
    for axis in axes:
        axis.set(xlabel='Bin displacement (cm)',xticks=[8,12,16])
        axis.spines[['top','right']].set_visible(False)
        axis.tick_params(labelsize=8)
    axes[0].set(ylabel='Successful placements (%)',ylim=(-4,104))
    axes[1].set(ylabel='Mean placement error (mm)')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='lower center',frameon=False,fontsize=8)
    fig.subplots_adjust(left=.10,right=.98,top=.93,bottom=.37,wspace=.39)
    dest=ROOT/'results/figures'
    dest.mkdir(exist_ok=True,parents=True)
    fig.savefig(dest/'placement_by_bin_displacement.png',bbox_inches='tight',dpi=180)
    plt.close(fig)
    with (dest/'placement_by_bin_displacement.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)


if __name__=='__main__':
    summarize()
