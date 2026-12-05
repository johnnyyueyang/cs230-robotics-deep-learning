"""Decode the supplementary movie, check scene provenance and make a review sheet."""
import argparse
import hashlib
import json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw


def sha(path):
    with path.open('rb') as h:
        return hashlib.file_digest(h, 'sha256').hexdigest()


def verify(movie, success_file, failure_file, same_model=False):
    folder = movie.parent
    edit = json.loads((folder/'video_edit.json').read_text())
    success = json.loads(success_file.read_text())
    failure = json.loads(failure_file.read_text())
    assert success['success'] and not failure['success']
    assert success['scene_seed'] == failure['scene_seed']
    if same_model:
        assert success['method'] == failure['method']
        assert success['input_sha256'] == failure['input_sha256']
        assert success['vision_predictions_sha256'] is not None
        assert success['vision_predictions_sha256'] == failure['vision_predictions_sha256']
    else:
        assert success['trial_id'] == failure['trial_id']
        assert np.array_equal(success['shift_xyz'], failure['shift_xyz'])
        assert success['goal_xyz'] == failure['goal_xyz']
    clips = edit['clips']
    assert len(clips) == 3
    assert clips[0]['frames'] == 148 and clips[0]['start'] == 0
    ids = [24, 112]
    labels = ['Human example 1', 'Human example 2']
    comparison_labels = ['Model success','Model failure'] if same_model else ['Camera update','Frozen goal']
    for label, clip in zip(comparison_labels, clips[1:]):
        for phase in [.31,.59,.94]:
            ids.append(clip['start'] + int(phase * clip['frames']))
            labels.append(label)
    reader = imageio.get_reader(movie)
    meta = reader.get_meta_data()
    selected = {}
    n=0
    for n, arr in enumerate(reader,1):
        if n-1 in ids:
            selected[n-1]=Image.fromarray(arr).resize((288,216), Image.Resampling.LANCZOS)
    reader.close()
    assert len(selected)==len(ids) and n==edit['frames'] and meta['fps']==24
    assert meta['size']==(960,720)
    assert len({hashlib.sha256(np.asarray(i).tobytes()).hexdigest() for i in selected.values()})==len(ids)
    sheet = Image.new('RGB',(288*4,240*2),'white')
    dr=ImageDraw.Draw(sheet)
    for j,(i,label) in enumerate(zip(ids,labels)):
        xy=(j%4*288,j//4*240)
        sheet.paste(selected[i],xy)
        dr.text((xy[0]+5,xy[1]+219),f'{label}   {i/24:.2f}s',fill='black')
    sheet.save(folder/'video_contact_sheet.jpg',quality=92)
    audit = {
        'video_sha256':sha(movie), 'decoded_frames':n,'fps':meta['fps'],
        'duration_seconds':n/meta['fps'],'resolution':meta['size'],'codec':meta['codec'],
        'scene_id':success['trial_id'],'test_scene_seed':success['scene_seed'],
        'failure_scene_id':failure['trial_id'],
        'comparison':'Same deployed model on success and failure scenes' if same_model else 'Same scene, updated versus frozen destination',
        'initial_bin_xyz':success['initial_goal_xyz'],'bin_shift_xyz':success['shift_xyz'],
        'success_method':success['method'],'failure_method':failure['method'],
        'success_destination_error_mm':1000*success['destination_error_m'],
        'failure_destination_error_mm':1000*failure['destination_error_m'],
        'human_source':'First 148 frames of source-verified two EgoVerse training excerpts; source video manifest identifies recordings and frame ranges.',
        'clip_result_sha256':[sha(success_file),sha(failure_file)],
    }
    (folder/'video_verification.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path)
    p.add_argument('--success-result',type=Path,required=True)
    p.add_argument('--failure-result',type=Path,required=True)
    p.add_argument('--same-model',action='store_true',help='Different scenes are permitted only with identical deployed method and frozen prediction-file hash.')
    args=p.parse_args()
    verify(args.video,args.success_result,args.failure_result,args.same_model)
