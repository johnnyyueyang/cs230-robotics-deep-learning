"""Compare calibration images with/without a physics step after a joint update."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from learn_heatmap import Heatmap, predict
from learn_goal import color_features, metric

ROOT=Path(__file__).resolve().parents[2]


def compare(reference, advanced):
    base_rows=json.loads((reference/'scenes.json').read_text())
    new_rows=json.loads((advanced/'scenes.json').read_text())
    out={}
    sheet=Image.new('RGB',(4*200,2*167),'white')
    draw=ImageDraw.Draw(sheet)
    for split in ['train','val']:
        old=[r for r in base_rows if r['split']==split]
        new=[r for r in new_rows if r['split']==split]
        keys=['split','index','x','y','pose_trial','pose_row']
        assert all(a[k]==b[k] for a,b in zip(old,new) for k in keys)
        a=np.load(reference/f'{split}.npz',allow_pickle=False)
        b=np.load(advanced/f'{split}.npz',allow_pickle=False)
        assert np.array_equal(a['xy_m'][:len(new)],b['xy_m'])
        before=a['rgb'][:len(new)]
        after=b['rgb']
        # Upper robot silhouette crop, from the independent calibration diagnostic.
        old_crop=before[:,12:55,60:116].astype(float)
        new_crop=after[:,12:55,60:116].astype(float)
        delta=np.abs(old_crop-new_crop).mean(axis=(1,2,3))
        out[split]={
            'count':len(new),'matched_bin_centers_and_pose_ids':True,
            'upper_arm_crop_xyxy':[60,12,116,55],
            'mean_pixel_std_across_poses_before':float(old_crop.std(0).mean()),
            'mean_pixel_std_across_poses_after':float(new_crop.std(0).mean()),
            'median_paired_pixel_absolute_difference':float(np.median(delta)),
            'maximum_realized_vs_requested_joint_delta':float(max(r['render_pose_max_joint_delta'] for r in new))
        }
        if split=='val':
            truth=b['xy_m']
            detector=np.load(ROOT/'results/vision/color_baseline.npz')['weights']
            scores={'cyan':{'before':metric(color_features(before)@detector,truth),
                            'after':metric(color_features(after)@detector,truth)}}
            for condition,cp in [('standard',ROOT/'results/vision/heatmap_seed0.pt'),
                                 ('augmented',ROOT/'results/appearance/augmented_seed0.pt')]:
                model=Heatmap()
                model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True)['state'])
                scores[condition]={'before':metric(predict(model,before,'cpu'),truth),
                                   'after':metric(predict(model,after,'cpu'),truth)}
            out[split]['frozen_seed0_localization']=scores
            for col,i in enumerate([0,len(new)//3,2*len(new)//3,len(new)-1]):
                for row,images in enumerate([before,after]):
                    xy=(col*200,row*167)
                    sheet.paste(Image.fromarray(images[i]).resize((200,150)), xy)
                    draw.text((xy[0]+3,xy[1]+151),f'pose {i} / {0 if row==0 else 2} physics steps',fill='black')
    out['scope']='Post-hoc paired image diagnostic; the external test images were unchanged. Frozen models were evaluated only. Dynamics update can alter visible state of the arm; camera and bin centers stay fixed.'
    (advanced/'render_diagnostic.json').write_text(json.dumps(out,indent=2))
    sheet.save(advanced/'render_diagnostic.jpg',quality=96)
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=ROOT/'data/vision')
    p.add_argument('--advanced',type=Path,default=ROOT/'results/vision_pose_diagnostic')
    args=p.parse_args()
    torch.set_num_threads(3)
    compare(args.reference,args.advanced)
