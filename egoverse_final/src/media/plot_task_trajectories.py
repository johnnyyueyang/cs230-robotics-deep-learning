"""Plot measured human and robot paths in the first held-out recording/scene."""
import argparse
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src/learning'))
from predict import canonical_predict


def plot(output):
    data=np.load(ROOT/'results/learning/causal_dataset.npz',allow_pickle=False)
    weights=dict(np.load(ROOT/'checkpoints/learning/wang/prefix_mlp_seed0.npz',allow_pickle=False))
    index=int(np.flatnonzero(data['split']=='test')[0])
    tokens=data['sequence'][index,3]
    geo=data['geometry'][index,3]
    cm=100*float(data['distance'][index])
    phases=np.linspace(.5,1,101,dtype=np.float32)
    prediction=canonical_predict(tokens,geo,phases,weights)*cm
    truth=data['curves'][index]*cm
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.6))
    a,b=axes
    a.plot(truth[:,0],truth[:,2],color='#8c9296',lw=2.2,label='Recorded hand')
    a.plot(tokens[:,0]*cm,tokens[:,2]*cm,'o-',ms=2,color='#203d58',label='Observed hand')
    a.plot(prediction[:,0],prediction[:,2],color='#008a80',lw=1.8,label='Predicted remainder')
    a.set(xlabel='Distance along goal direction (cm)',ylabel='Height relative to start (cm)',title='Human motion forecast')
    a.legend(frameon=False,fontsize=7)
    scene=ROOT/'results/sim/test'
    colors={'frozen':'#bf5f28','vision_prefix':'#007c77'}
    labels={'frozen':'Frozen goal','vision_prefix':'Camera + learned path'}
    for method,color in colors.items():
        record=json.loads((scene/method/'trial_000_result.json').read_text())
        trace=np.load(scene/method/'trial_000_transport.npz')['measured_tcp'][:,:2]*100
        if method=='frozen':
            b.plot(trace[:480,0],trace[:480,1],color='#203d58',linewidth=2,label='Before bin moves')
            b.scatter(*trace[479],color='#203d58',s=15,zorder=5)
            g0=np.array(record['initial_goal_xyz'])[:2]*100
            g1=np.array(record['goal_xyz'])[:2]*100
            b.scatter(*g0,color='#9c765c',marker='x',s=46)
            b.scatter(*g1,edgecolor='#12373e',facecolor='none',marker='s',s=85,zorder=5)
            b.annotate('',xy=g1,xytext=g0,arrowprops=dict(arrowstyle='->',color='#888888',ls=':'))
        b.plot(trace[479:,0],trace[479:,1],color=color,linewidth=1.8,label=labels[method])
        obj=np.array(record['final_cube_xyz'])[:2]*100
        b.scatter(*obj,color=color,s=28,edgecolor='white',linewidth=.5,zorder=6)
    b.set(xlabel='Robot frame x (cm)',ylabel='Robot frame y (cm)',title='Robot gripper, viewed from above')
    b.legend(frameon=False,fontsize=7)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=7)
        ax.title.set_fontsize(10)
        ax.xaxis.label.set_size(8);ax.yaxis.label.set_size(8)
    fig.tight_layout()
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=190,bbox_inches='tight')
    plt.close(fig)
    manifest=dict(human_segment_index=index,recording=str(data['episode'][index]),robot_scene=0,
                  selection='First accepted Wang test segment and first frozen robot scene. Different tasks and coordinate systems. Colored dots show final cube centers; open square denotes moved bin center.')
    output.with_suffix('.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'results/figures/human_robot_paths.png')
    plot(p.parse_args().output)
