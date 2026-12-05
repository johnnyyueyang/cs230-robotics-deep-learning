"""Prespecify a recording-balanced training-only segmentation audit.

This creates a sample and contact sheets; it does not label them automatically.
An optional local data-access helper downloads public source previews to work/.
"""
from pathlib import Path
import argparse,json,hashlib,time,concurrent.futures,sys
import numpy as np
from prepare_data import ROOT,MILESTONE

SEED=20261204
PREVIOUSLY_AUDITED={'2025-11-26-01-22-23-656000','2025-12-17-19-51-57-805000'}

def sample(root=ROOT,milestone=MILESTONE):
    root=Path(root);milestone=Path(milestone);out=root/'results/learning/segmentation_audit';out.mkdir(parents=True,exist_ok=True)
    segments=json.loads((milestone/'data/processed/segments.json').read_text());sources={r['episode_hash']:r for r in json.loads((milestone/'data/source_episodes.json').read_text())}
    eligible=sorted({s['episode'] for s in segments if s['split']=='train'}-PREVIOUSLY_AUDITED)
    rng=np.random.default_rng(SEED);recordings=sorted(rng.choice(eligible,size=32,replace=False));chosen=[]
    for eid in recordings:
        options=[(i,s) for i,s in enumerate(segments) if s['episode']==eid and s['split']=='train'];index,s=options[int(rng.integers(len(options)))];r=sources[eid]
        chosen.append({'audit_index':len(chosen),'global_segment_index':index,**s,'source_mp4_uri':r['zarr_mp4_path'],'license':r['license'],'label':None,'reviewer_note':None})
    record={'seed':SEED,'sample_size':32,'eligible_training_recordings':len(eligible),'sampling':'Uniform without replacement over eligible contributing training recordings, then uniform accepted segment within each selected recording.','excluded_prior_training_audit_recordings':sorted(PREVIOUSLY_AUDITED),'categories':['object_transfer','empty_hand_return','container_reset','uncertain'],'reviewer':'AI assistant visual review; not an independent robotics expert or ground-truth annotation.','prespecified_rules':['object_transfer: visible object carried from table toward/into target container.','empty_hand_return: hand moves back without visibly carrying the object.','container_reset: motion primarily lifts/tips/repositions the container.','uncertain: occlusion, ambiguity or inadequate frames prevent confident category choice.'],'limitations':['Recording-balanced training-only diagnostic, not a random sample of every segment or held-out subjects.','Videos and pose rows are from the same public processed EgoVerse source.','No thresholds, labels used for training, model weights or test selection will change because of this audit.'],'rows':chosen}
    path=out/'sample_plan.json'
    if path.exists():
        old=json.loads(path.read_text());assert [(r['episode'],r['global_segment_index']) for r in old['rows']]==[(r['episode'],r['global_segment_index']) for r in chosen]
    else:path.write_text(json.dumps(record,indent=2))
    print(json.dumps({'sample_size':32,'eligible_recordings':len(eligible),'selected_labs':{lab:sum(r['lab']==lab for r in chosen) for lab in ['rl2','eth']},'sample_plan_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}));return record

def download_and_render(root,workspace,access_helper):
    import cv2
    from PIL import Image,ImageDraw
    root=Path(root);workspace=Path(workspace);out=root/'results/learning/segmentation_audit';plan=json.loads((out/'sample_plan.json').read_text());scratch=workspace/'work/final_learning/audit_previews';scratch.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(Path(access_helper)));from access import clients
    connection,s3=clients();connection.close()
    def fetch(row):
        eid=row['episode'];path=scratch/f'{eid}.mp4';uri=row['source_mp4_uri'];started=time.perf_counter()
        if not path.exists():s3.download_file('rldb',uri.removeprefix('s3://rldb/'),str(path))
        digest=hashlib.sha256(path.read_bytes()).hexdigest();cap=cv2.VideoCapture(str(path));fps=float(cap.get(cv2.CAP_PROP_FPS));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps<=0:raise RuntimeError('Source preview could not be decoded: '+eid)
        first=row['start_frame'];last=row['end_frame'];frames=np.linspace(max(0,first-8),min(count-1,last+8),8).round().astype(int)
        sheet=Image.new('RGB',(1280,550),'white');draw=ImageDraw.Draw(sheet)
        for j,index in enumerate(frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(index));ok,bgr=cap.read()
            if not ok:raise RuntimeError('Missing frame '+str(index)+' in '+eid)
            image=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));image.thumbnail((320,240));x=(j%4)*320;y=(j//4)*275;sheet.paste(image,(x,y));draw.text((x+3,y+242),f'Audit{row["audit_index"]:02d} {row["lab"]} f{index} ({index/fps:.3f}s)',fill='black')
        cap.release();sheetpath=out/f'audit_{row["audit_index"]:02d}.jpg';sheet.save(sheetpath,quality=90)
        return {'audit_index':row['audit_index'],'episode':eid,'source_mp4_uri':uri,'source_sha256':digest,'bytes':path.stat().st_size,'fps':fps,'video_frames':count,'accepted_video_start_s':first/fps,'accepted_video_end_s':last/fps,'review_frames':frames.tolist(),'contact_sheet':sheetpath.name,'contact_sheet_sha256':hashlib.sha256(sheetpath.read_bytes()).hexdigest(),'local_work_path':str(path),'seconds':time.perf_counter()-started}
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        for result in executor.map(fetch,plan['rows']):results.append(result);print('AUDIT_SOURCE_READY',result['audit_index'],result['bytes'],flush=True)
    (out/'source_manifest.json').write_text(json.dumps(results,indent=2));return results

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--download',action='store_true');p.add_argument('--workspace',type=Path,default=ROOT.parents[1]);p.add_argument('--access-helper',type=Path);a=p.parse_args();sample(a.root)
    if a.download:
        if a.access_helper is None:raise ValueError('--access-helper is required for optional preview retrieval; no credentials are embedded.')
        download_and_render(a.root,a.workspace,a.access_helper)
