"""Additional hue-invariant control, selected only on corrected validation data."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import time
import numpy as np
from appearance_study import geometry_features, transform, CONDITIONS
from learn_goal import metric

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/vision_corrected/geometry'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, obj):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')


def freeze():
    if (OUT/'protocol.json').exists():raise FileExistsError('Protocol already frozen')
    save('protocol.json',{
        'frozen_utc':datetime.now(timezone.utc).isoformat(),
        'source_sha256':sha(__file__),
        'feature_source_sha256':sha(Path(__file__).with_name('appearance_study.py')),
        'threshold_grid':[.6,.7,.8,.9],
        'algorithm':'Exact prior saturation geometry: largest nonborder component of 8..800 pixels above ratio times per-image99.9th percentile saturation, V>.05. Fixed fallback normalized pixel(.5,.75). Quadratic centroid features fit XY by least squares.',
        'fit_data':'corrected4800 training images; ratio minimizes corrected960 clean validation mean Euclidean error',
        'test':'Same60 fresh scenes and four frozen appearance conditions; only open after neural selection is frozen. No physical execution of this additional control.',
        'reason':'Previous appearance study had a competitive non-neural hue-invariant baseline; retain it in the new comparison.',
    })


def check():
    packet=json.loads((OUT/'protocol.json').read_text())
    assert packet['source_sha256']==sha(__file__)
    assert packet['feature_source_sha256']==sha(Path(__file__).with_name('appearance_study.py'))
    return packet


def fit():
    check();started=time.perf_counter()
    tr=np.load(ROOT/'data/vision_corrected/train.npz',allow_pickle=False)
    va=np.load(ROOT/'data/vision_corrected/val.npz',allow_pickle=False)
    x,y=tr['rgb'],tr['xy_m'];vx,vy=va['rgb'],va['xy_m']
    assert len(x)==4800 and len(vx)==960
    candidates=[]
    for ratio in [.6,.7,.8,.9]:
        f,found=geometry_features(x,ratio)
        weights=np.linalg.lstsq(f,y,rcond=None)[0]
        vf,vfound=geometry_features(vx,ratio)
        row={'ratio':ratio,'train':metric(f@weights,y),'validation':metric(vf@weights,vy),
             'train_components_found':int(found.sum()),'validation_components_found':int(vfound.sum()),
             'weights':weights.tolist()}
        candidates.append(row)
        print(ratio,row['validation']['mean_mm'],flush=True)
    chosen=min(candidates,key=lambda c:c['validation']['mean_mm'])
    np.savez(OUT/'checkpoint.npz',ratio=chosen['ratio'],weights=chosen['weights'])
    save('selection.json',{'frozen_utc':datetime.now(timezone.utc).isoformat(),
        'protocol_sha256':sha(OUT/'protocol.json'),'checkpoint_sha256':sha(OUT/'checkpoint.npz'),
        'data_sha256':{s:sha(ROOT/f'data/vision_corrected/{s}.npz') for s in ['train','val']},
        'candidates':candidates,'selected_ratio':chosen['ratio'],'seconds':time.perf_counter()-started,
        'fresh_test_read':False})


def evaluate():
    from PIL import Image
    check()
    selected=json.loads((OUT/'selection.json').read_text())
    assert selected['checkpoint_sha256']==sha(OUT/'checkpoint.npz')
    neural=ROOT/'results/vision_corrected'
    frozen=json.loads((neural/'selection_frozen.json').read_text())
    assert frozen['all18fits_complete']
    manifest=json.loads((neural/'fresh_test_manifest.json').read_text())
    assert manifest['scene_seed']==2026120412
    sources=sorted(manifest['image_hashes'])
    assert len(sources)==60
    arrays=[];ids=[]
    for relative in sources:
        path=ROOT/relative
        assert sha(path)==manifest['image_hashes'][relative]
        with Image.open(path) as image:
            arrays.append(np.asarray(image.convert('RGB').resize((160,120),Image.Resampling.LANCZOS)))
        ids.append(int(path.name.split('_')[1]))
    images=np.stack(arrays);ids=np.array(ids)
    reference=np.load(neural/'fresh_predictions.npz',allow_pickle=False)
    assert np.array_equal(reference['trial_ids'],ids)
    truth=reference['target_xy_m'];checkpoint=np.load(OUT/'checkpoint.npz',allow_pickle=False)
    predictions={};scores={};contrasts={}
    draws=np.random.default_rng(2026120418).integers(0,60,(10000,60))
    for condition in CONDITIONS:
        feat,found=geometry_features(transform(images,condition),float(checkpoint['ratio']))
        pred=feat@checkpoint['weights'];predictions[condition]=pred
        scores[condition]={**metric(pred,truth),'components_found':int(found.sum())}
        control_error=np.linalg.norm(pred-truth,axis=-1)*1000
        for variant in ['corrected4800_mild','corrected4800_broad']:
            errors=np.linalg.norm(reference[f'{variant}__{condition}']-truth[None],axis=-1)*1000
            diff=errors.mean(0)-control_error
            contrasts[f'{variant}__{condition}']={'neural_minus_geometry_mean_mm':float(diff.mean()),
                'paired_scene_ci95_mm':np.quantile(diff[draws].mean(1),[.025,.975]).tolist()}
    np.savez_compressed(OUT/'predictions.npz',trial_ids=ids,target_xy_m=truth,**predictions)
    save('evaluation.json',{'evaluated_utc':datetime.now(timezone.utc).isoformat(),
        'scene_seed':2026120412,'independent_scenes':60,'selected_ratio':float(checkpoint['ratio']),
        'selection_sha256':sha(OUT/'selection.json'),'neural_selection_sha256':sha(neural/'selection_frozen.json'),
        'fresh_manifest_sha256':sha(neural/'fresh_test_manifest.json'),'metrics':scores,'contrasts':contrasts,
        'bootstrap_seed':2026120418,'bootstrap_draws':10000,
        'scope':'Image localization only. Neural errors averaged within scene across three seeds; scene-paired intervals. All failures retained.'})
    print(json.dumps(scores,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['freeze','fit','evaluate'])
    args=parser.parse_args()
    globals()[args.action]()
