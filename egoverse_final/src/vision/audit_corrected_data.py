"""Verify corrected rendered data against source traces and archived draw schedules."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from learn_heatmap import project
from learn_goal import color_features

ROOT=Path(__file__).resolve().parents[2]


def main():
    new=ROOT/'data/vision_corrected';old=ROOT/'data/vision'
    output=ROOT/'results/vision_corrected';output.mkdir(parents=True,exist_ok=True)
    collection=json.loads((new/'collection.json').read_text())
    rows=json.loads((new/'scenes.json').read_text());oldrows=json.loads((old/'scenes.json').read_text())
    source=ROOT.parent/'egoverse_milestone/results/isaac_batch/learned/endpoint_bc_seed0'
    poses={}
    for path in source.glob('trial_*_states.csv'):
        trial=int(path.stem.split('_')[1]);poses[trial]=[r for r in csv.DictReader(path.open()) if r['phase']=='transport policy']
    checks={};groups={};stats={};sheet=Image.new('RGB',(960,600),'white');draw=ImageDraw.Draw(sheet)
    for split in ('train','val'):
        pack=np.load(new/f'{split}.npz',allow_pickle=False);base=np.load(old/f'{split}.npz',allow_pickle=False)
        selected=[r for r in rows if r['split']==split];original=[r for r in oldrows if r['split']==split]
        n=len(pack['rgb']);m=len(base['rgb']);assert n==(4800 if split=='train' else 960)
        assert np.isfinite(pack['xy_m']).all() and np.isfinite(pack['actual_q']).all()
        assert np.array_equal(pack['xy_m'][:m],base['xy_m'])
        for i,r in enumerate(selected):
            assert r['index']==i
            source_row=poses[r['pose_trial']][r['pose_row']]
            requested=np.array([float(source_row[f'q{j}']) for j in range(9)])
            xyz=np.array([float(source_row[f'cube_{a}']) for a in 'xyz'])
            assert np.array_equal(requested,pack['requested_q'][i]) and np.array_equal(xyz,pack['cube_xyz'][i])
            assert np.array_equal(r['actual_joint_positions'],pack['actual_q'][i])
            assert abs(r['render_pose_max_joint_delta']-np.max(abs(requested-pack['actual_q'][i])))<1e-12
            if i<m:
                assert all(r[k]==original[i][k] for k in ('split','index','x','y','pose_trial','pose_row'))
        groups[split]=set(pack['pose_trial'].tolist())
        oldcrop=base['rgb'][:,12:55,60:116].astype(float);newcrop=pack['rgb'][:m,12:55,60:116].astype(float)
        uv=project(pack['xy_m']);observed=color_features(pack['rgb'])[:,1:3]*[160,120]
        lags={str(lag):float(np.median(np.linalg.norm(observed[2:]-uv[2-lag:n-lag],axis=1))) for lag in (0,1,2)}
        assert lags['0']<lags['1'] and lags['0']<lags['2'],'Pixel labels appear stale'
        newstd=float(newcrop.std(0).mean());assert newstd>5.
        stats[split]={'count':n,'old_count':m,'pose_group_ids':sorted(groups[split]),'unique_pose_pairs':len(set(zip(pack['pose_trial'],pack['pose_row']))),'matched_draws':m,'old_upper_arm_pixel_std':float(oldcrop.std(0).mean()),'corrected_upper_arm_pixel_std_same_draws':newstd,'median_paired_crop_pixel_difference':float(np.median(np.abs(oldcrop-newcrop).mean((1,2,3)))),'max_actual_requested_joint_delta_rad':float(np.max(abs(pack['actual_q']-pack['requested_q']))),'current_vs_lagged_color_center_error_pixels':lags,'sha256':hashlib.sha256((new/f'{split}.npz').read_bytes()).hexdigest()}
        checks[split]={'finite':True,'exact_archived_nested_draws':True,'source_joint_and_cube_positions_exact':True,'requested_and_realized_joint_metadata_match':True,'rendered_upper_arm_varies':True,'current_labels_better_than_lagged':True}
        if split=='val':
            for col,i in enumerate([0,1,2,3,4,5]):
                for row,images in enumerate((base['rgb'],pack['rgb'])):
                    y=row*150;sheet.paste(Image.fromarray(images[i]),(col*160,y));draw.text((col*160+3,y+122),f'{"static" if row==0 else "corrected"} pose {i}',fill='black')
                canvas=Image.fromarray(pack['rgb'][i]).resize((160,120));u,v=uv[i];ImageDraw.Draw(canvas).ellipse((u-3,v-3,u+3,v+3),outline='red',width=1)
                sheet.paste(canvas,(col*160,300));draw.text((col*160+3,422),'projected bin label',fill='black')
    assert not groups['train'] & groups['val']
    result={'passed':True,'checks':checks,'statistics':stats,'disjoint_train_val_pose_groups':True,'renderer_physics_time_delta_max':collection['max_render_physics_time_delta'],'collection_source_sha256':collection['source_sha256'],'scope':'Calibration frames use visual-only held cube/bin with recorded source poses; robot task evaluation uses actual contacts. Repeated pose draws vary bin centers; independent validation pose groups are10, not960independent robot identities. Fresh physical test is excluded from this audit/selection.'}
    (output/'data_audit.json').write_text(json.dumps(result,indent=2));sheet.crop((0,0,960,450)).save(output/'pose_and_label_audit.png')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
