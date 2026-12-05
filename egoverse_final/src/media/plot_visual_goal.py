"""Show localization on the clean and hue-shifted view of one fixed test scene."""
import argparse
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src/vision'))
from learn_heatmap import project
from appearance_study import transform


def get_xy(file, trial):
    with np.load(file, allow_pickle=False) as data:
        idx = np.where(data['trial_ids'] == trial)[0]
        assert len(idx) == 1
        return data['predicted_goal_xy'][idx[0]]


def draw(trial, dest):
    image = ROOT/f'results/sim/test/smooth_correction/trial_{trial:03d}_postshift.png'
    with Image.open(image) as original:
        frame = np.array(original.convert('RGB').resize((160,120), Image.Resampling.LANCZOS))
    with np.load(ROOT/'results/sim/inputs/test.npz', allow_pickle=False) as scenes:
        truth = (scenes['goals'] + scenes['shifts'])[trial,:2]
    clean = get_xy(ROOT/'results/vision/robot_goals.npz',trial)
    shifted = get_xy(ROOT/'results/appearance/novel_hue_standard_goals.npz',trial)
    robust = get_xy(ROOT/'results/appearance/novel_hue_augmented_goals.npz',trial)
    shifted_view = transform(frame[None], 'hue_shift')[0]
    entries = [('Original view',frame,clean),('Color shift',shifted_view,shifted),('Color shift + augmentation',shifted_view,robust)]
    fig, axes = plt.subplots(1,3,figsize=(7,2.5))
    for axis, (name, rgb, pred) in zip(axes,entries):
        axis.imshow(rgb)
        u,v = project(np.array([truth,pred])).T
        axis.scatter(u[0],v[0],s=68,facecolors='none',edgecolors='white',linewidths=1.5)
        axis.scatter(u[1],v[1],s=63,c='#ed4581',marker='+',linewidths=1.8)
        axis.set_title(name,fontsize=9)
        axis.set_xlabel(f'Position error {np.linalg.norm(pred-truth)*1000:.1f} mm',fontsize=8)
        axis.set_xlim(-.5,159.5)
        axis.set_ylim(119.5,-.5)
        axis.set_xticks([])
        axis.set_yticks([])
    handles=[Line2D([],[],linestyle='',marker='o',markeredgecolor='#2a343d',markerfacecolor='none',label='True bin center'),
             Line2D([],[],linestyle='',marker='+',markeredgecolor='#ed4581',label='Camera estimate')]
    fig.legend(handles=handles, loc='lower center',ncol=2,frameon=False,fontsize=8)
    fig.subplots_adjust(left=.015,right=.985,top=.89,bottom=.24,wspace=.10)
    dest.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(dest,bbox_inches='tight',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial',type=int,default=0,help='Fixed first test scene for the qualitative figure.')
    parser.add_argument('--output',type=Path,default=ROOT/'results/appearance/scene0_localization.png')
    opts=parser.parse_args()
    draw(opts.trial, opts.output)
