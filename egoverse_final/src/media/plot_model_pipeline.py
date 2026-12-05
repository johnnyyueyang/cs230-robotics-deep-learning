"""Draw the two evaluated learning interfaces without implying joint training."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]


def box(ax, x, y, width, height, text, color='#edf4fb', size=8.3):
    ax.add_patch(FancyBboxPatch((x,y), width,height,
        boxstyle='round,pad=0.012,rounding_size=0.025', linewidth=.85,
        edgecolor='#4c6681', facecolor=color))
    ax.text(x+width/2,y+height/2,text,ha='center',va='center',fontsize=size,
            color='#182f46',linespacing=1.35)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,
                linewidth=1.05,color='#4c6681'))


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42})
    fig,ax=plt.subplots(figsize=(7.2,3.25))
    ax.set(xlim=(0,7.2),ylim=(0,3.25));ax.axis('off')
    ax.text(.03,3.12,'A   Forecasting future human motion',fontsize=10,weight='bold',color='#182f46')
    box(ax,.04,2.21,1.38,.62,'Observed hand track\n16 positions + times\nCanonical coordinates')
    box(ax,1.68,2.21,1.45,.62,'Prefix encoder\nMLP: 64 → 64 → 32\nGRU: 40 hidden units',size=8.0)
    box(ax,3.39,2.21,1.43,.62,'Query decoder\nTwo layers of width 64\n3D residual output')
    box(ax,5.08,2.21,2.04,.62,'Constrained prediction\nLine to goal + residual\nFixed start and end',color='#eaf3ea')
    for a,b in [(1.42,1.68),(3.13,3.39),(4.82,5.08)]:arrow(ax,(a,2.52),(b,2.52))
    ax.text(3.38,1.99,'Decoder also receives known geometry and phase.',fontsize=8.1,color='#536579')
    ax.text(.03,1.68,'B   Locating a moved destination for physical execution',fontsize=10,weight='bold',color='#182f46')
    box(ax,.04,.72,1.16,.65,'Camera image\n160 × 120 × 3\nRGB values / 255')
    box(ax,1.40,.72,1.72,.65,'Convolutional network\n16 → 24 → 32 → 32 → 24 → 1\n27,849 parameters',size=7.5)
    box(ax,3.32,.72,1.12,.65,'30 × 40 heatmap\nSpatial softmax\nExpected pixel',size=7.9)
    box(ax,4.64,.72,1.06,.65,'Calibrated ray\nPlane intersection\nBin center (x, y)',size=7.8)
    box(ax,5.90,.72,1.22,.65,'Smooth correction\nHuman-trained path\nRobot joint control',color='#eaf3ea',size=7.8)
    for a,b in [(1.20,1.40),(3.12,3.32),(4.44,4.64),(5.70,5.90)]:arrow(ax,(a,1.045),(b,1.045))
    ax.text(.04,.39,'The forecasting study and the visual controller are evaluated separately.',fontsize=8.0,color='#536579')
    ax.text(.04,.15,'Physical tests share the milestone transport path. Grasping and release use fixed routines.',fontsize=8.0,color='#536579')
    fig.subplots_adjust(left=.015,right=.995,bottom=.02,top=.99)
    out=ROOT/'report/figures';out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/'model_pipeline.pdf',bbox_inches='tight',pad_inches=.02)
    fig.savefig(out/'model_pipeline.png',dpi=200,bbox_inches='tight',pad_inches=.02)
    plt.close(fig)


if __name__=='__main__':main()
