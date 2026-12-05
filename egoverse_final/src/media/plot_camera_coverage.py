"""Show the first three matching calibration draws before and after repair."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
    fig, axes = plt.subplots(2,3,figsize=(7.2,3.9))
    for row, folder in enumerate(['vision','vision_corrected']):
        for column in range(3):
            path = ROOT/'data'/folder/f'train_{column:04d}.jpg'
            with Image.open(path) as image:
                axes[row,column].imshow(image)
            axes[row,column].set_xticks([]);axes[row,column].set_yticks([])
            for spine in axes[row,column].spines.values():spine.set_visible(False)
            if row == 0:axes[row,column].set_title(f'Training draw {column+1}',fontsize=9)
    axes[0,0].set_ylabel('Original collector',fontsize=9,labelpad=8)
    axes[1,0].set_ylabel('Corrected collector',fontsize=9,labelpad=8)
    fig.subplots_adjust(left=.055,right=.997,top=.93,bottom=.02,wspace=.025,hspace=.045)
    out=ROOT/'report/figures'
    fig.savefig(out/'camera_coverage.pdf',bbox_inches='tight',pad_inches=.02,dpi=180)
    fig.savefig(out/'camera_coverage.png',bbox_inches='tight',pad_inches=.02,dpi=180)
    plt.close(fig)


if __name__=='__main__':main()
