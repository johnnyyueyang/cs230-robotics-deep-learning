"""Extract weakly labelled transport motions from licensed EgoVerse Aria recordings.

No simulated or hand-authored trajectory is a training target. Whole labs are split
before segmentation. Pinch thresholds are a heuristic, NOT object/contact labels.
"""
from pathlib import Path
import argparse, collections, hashlib, json, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = dict(close_m=.065, open_m=.075, max_gap_s=.100, min_duration_s=.30,
           max_duration_s=6., min_distance_m=.08, max_distance_m=.60,
           max_endpoint_height_m=.12, min_lift_m=.015, max_lift_m=.40,
           max_path_ratio=3., max_orientation_excursion_rad=1.05, phase_samples=101)
# These four recordings were visually inspected to develop the segmentation
# heuristic. They are permanently excluded from model fitting and evaluation.
CALIBRATION_IDS = frozenset([
    '2025-11-24-21-31-56-394000', '2025-12-17-19-18-58-962000',
    '2025-12-17-20-05-52-345000', '2025-12-17-20-14-09-499000',
])

def smooth(x, n=5):
    pad = [(n//2,n//2)] + [(0,0)]*(x.ndim-1)
    xp = np.pad(x,pad,mode='edge')
    return np.stack([xp[i:i+len(x)] for i in range(n)]).mean(0)

def candidates(pos, pinch, t):
    """Hysteresis spans; reset at every missing-data gap, never bridge it."""
    boundary = np.r_[True, np.diff(t) > CFG['max_gap_s']]
    block_ids = np.cumsum(boundary)
    for block in np.unique(block_ids):
        ids=np.flatnonzero(block_ids==block)
        if len(ids)<15: continue
        pp=smooth(pinch[ids])
        start=None
        for j,p in enumerate(pp):
            if start is None and p < CFG['close_m']: start=j
            elif start is not None and p > CFG['open_m']:
                yield ids[start], ids[j]
                start=None

def process(root=ROOT):
    began=time.perf_counter(); data=root/'data'; out=data/'processed'; out.mkdir(exist_ok=True)
    rows=json.loads((data/'source_episodes.json').read_text())
    if isinstance(rows,dict): rows=rows.get('episodes',rows.get('rows'))
    lab_split={'rl2':'train','eth':'train','song':'val','wang':'test'}
    curves=[]; meta=[]; rejects=collections.Counter(); episodes=[]; total_frames=0; gaps=0
    calibration_frames=0; calibration_gaps=0; calibration_episodes=[]
    for row in rows:
        eid=row['episode_hash']; f=data/'episodes'/f'{eid}.npz'
        if not f.exists(): continue
        a=np.load(f); p=np.asarray(a['pos'],float); pinch=np.asarray(a['pinch'],float)
        t=(a['timestamps']-a['timestamps'][0])*1e-9
        total_frames+=len(p); episode_gaps=int(np.sum(np.diff(t)>CFG['max_gap_s'])); gaps+=episode_gaps
        if eid in CALIBRATION_IDS:
            calibration_frames+=len(p); calibration_gaps+=episode_gaps
            calibration_episodes.append(dict(episode=eid,lab=row['lab'],split='calibration',
                                            operator=row.get('operator'),frames=len(p)))
            continue
        lab=row['lab'].lower(); split=lab_split[lab]
        episodes.append(dict(episode=eid,lab=lab,split=split,operator=row.get('operator'),frames=len(p)))
        for start,end in candidates(p,pinch,t):
            dt=t[end]-t[start]
            if not CFG['min_duration_s']<=dt<=CFG['max_duration_s']: rejects['duration']+=1;continue
            traj=smooth(p[start:end+1]); displacement=traj[-1]-traj[0]
            distance=float(np.linalg.norm(displacement[:2]))
            if not CFG['min_distance_m']<=distance<=CFG['max_distance_m']: rejects['distance']+=1;continue
            if abs(displacement[2])>CFG['max_endpoint_height_m']: rejects['endpoint_height']+=1;continue
            phase=(t[start:end+1]-t[start])/dt
            line=traj[0]+phase[:,None]*displacement
            lift=float(np.max(traj[:,2]-line[:,2]))
            if not CFG['min_lift_m']<=lift<=CFG['max_lift_m']: rejects['lift']+=1;continue
            if not np.all(np.isfinite(traj)) or np.sum(np.linalg.norm(np.diff(traj,axis=0),axis=1))/distance>CFG['max_path_ratio']:
                rejects['quality']+=1;continue
            quat=np.asarray(a['quat'][start:end+1],float)
            norms=np.linalg.norm(quat,axis=1,keepdims=True)
            if not np.all(np.isfinite(quat)) or np.any(norms<1e-6):
                rejects['invalid_orientation']+=1;continue
            quat=quat/norms
            # Quaternion double-cover: abs(dot) makes q and -q equivalent.
            excursion=2*np.arccos(np.clip(np.abs(quat@quat[0]),0.,1.))
            max_excursion=float(np.max(excursion))
            if max_excursion>CFG['max_orientation_excursion_rad']:
                rejects['orientation_dump_reset']+=1;continue
            ux=np.r_[displacement[:2]/distance,0.]; uy=np.array([-ux[1],ux[0],0.])
            R=np.stack([ux,uy,[0.,0.,1.]],axis=1)
            canonical=(traj-traj[0])@R/distance
            grid=np.linspace(0,1,CFG['phase_samples'])
            q=np.stack([np.interp(grid,phase,canonical[:,k]) for k in range(3)],axis=-1)
            curves.append(q.astype('float32'))
            meta.append(dict(episode=eid,lab=lab,split=split,start_frame=int(start),end_frame=int(end),
                             duration_s=float(dt),distance_m=distance,dz_over_distance=float(displacement[2]/distance),
                             lift_m=lift,max_orientation_excursion_rad=max_excursion,
                             operator=row.get('operator'),start=traj[0].tolist(),end=traj[-1].tolist()))
    if not curves: raise RuntimeError('No accepted real motion segments; inspect data rather than synthesize results.')
    curves=np.stack(curves); split=np.array([m['split'] for m in meta])
    np.savez_compressed(out/'motions.npz',curves=curves,split=split,
                        distance=np.array([m['distance_m'] for m in meta],dtype='float32'),
                        dz=np.array([m['dz_over_distance'] for m in meta],dtype='float32'),
                        episode=np.array([m['episode'] for m in meta]))
    (out/'segments.json').write_text(json.dumps(meta,indent=2))
    (out/'splits.json').write_text(json.dumps(episodes,indent=2))
    (out/'calibration_exclusions.json').write_text(json.dumps(calibration_episodes,indent=2))
    assert len(calibration_episodes)==len(CALIBRATION_IDS), 'Calibration source unexpectedly missing'
    assert not CALIBRATION_IDS.intersection(m['episode'] for m in meta), 'Calibration leakage'
    # Defensive checks: no recording or identified operator occurs in two splits.
    for key in ['episode','operator']:
        sets=[{e[key] for e in episodes if e['split']==s and e[key]} for s in ['train','val','test']]
        assert not any(sets[i]&sets[j] for i in range(3) for j in range(i+1,3)), f'{key} leakage'
    summary=dict(configuration=CFG,source_recordings=len(episodes)+len(calibration_episodes),
                 source_frames=total_frames,gaps_over_100ms=gaps,
                 model_source_recordings=len(episodes),model_source_frames=total_frames-calibration_frames,
                 model_source_gaps_over_100ms=gaps-calibration_gaps,
                 calibration_excluded_recordings=len(calibration_episodes),
                 calibration_excluded_frames=calibration_frames,
                 calibration_excluded_ids=sorted(CALIBRATION_IDS),
                 source_recordings_by_split=dict(collections.Counter(e['split'] for e in episodes)),
                 accepted_segments_by_split=dict(collections.Counter(split)),
                 accepted_recordings_by_split={s:len({m['episode'] for m in meta if m['split']==s}) for s in ['train','val','test']},
                 rejection_counts=dict(rejects),seconds=time.perf_counter()-began,
                 processed_sha256=hashlib.sha256((out/'motions.npz').read_bytes()).hexdigest(),
                 limitations=['Weak pinch-based segmentation; no verified contact or object tracks.',
                              'Four calibration recordings across the four labs informed segmentation and are excluded from every model split.',
                              'Preprocessing has seen calibration examples from test-lab operators; model weights have not.',
                              'Lift/quality filtering selects transport-like arcs and excludes many valid behaviors.',
                              'Endpoints are given conditioning inputs; future endpoint extraction is not online perception.',
                              'Canonical retargeting preserves relative shape; fixed downward robot orientation is engineered.'])
    (out/'preprocessing_summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=ROOT)
    process(ap.parse_args().root)
