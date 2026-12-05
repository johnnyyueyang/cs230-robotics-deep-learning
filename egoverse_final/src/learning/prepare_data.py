"""Build leakage-audited causal prefixes from real archived EgoVerse positions."""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
from predict import causal_tokens

ROOT=Path(__file__).resolve().parents[2]
MILESTONE=ROOT.parent/'egoverse_milestone'
PREFIXES=np.array([0.,.1,.25,.5],dtype='float32')

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare(root=ROOT,milestone=MILESTONE):
    root=Path(root);milestone=Path(milestone);out=root/'results/learning';out.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();segments=json.loads((milestone/'data/processed/segments.json').read_text())
    source=milestone/'data/processed/motions.npz';original=np.load(source)
    seq=np.zeros((len(segments),len(PREFIXES),16,4),dtype='float32');geometry=np.zeros((len(segments),len(PREFIXES),3),dtype='float32')
    raw_hashes={};causality_tests=0;current=None
    for i,s in enumerate(segments):
        eid=s['episode']
        if eid!=current:
            path=milestone/'data/episodes'/f'{eid}.npz';a=np.load(path);position=a['pos'];timestamps=a['timestamps'];raw_hashes[eid]=sha(path);current=eid
        lo=s['start_frame'];hi=s['end_frame'];p=position[lo:hi+1].astype(float)
        t=(timestamps[lo:hi+1]-timestamps[lo]).astype(float);phase=t/t[-1]
        for j,alpha in enumerate(PREFIXES):
            seq[i,j],geometry[i,j],_=causal_tokens(p,phase,s['start'],s['end'],float(alpha))
            # Known start/goal stay fixed while ALL future raw positions change.
            changed=p.copy();changed[phase>float(alpha)+1e-12]=1e6
            test,geo,_=causal_tokens(changed,phase,s['start'],s['end'],float(alpha))
            assert np.array_equal(test,seq[i,j]) and np.array_equal(geo,geometry[i,j]);causality_tests+=1
    for key in ['episode','operator']:
        groups=[{s[key] for s in segments if s['split']==split} for split in ['train','val','test']]
        assert not any(groups[i]&groups[j] for i in range(3) for j in range(i+1,3))
    excluded=json.loads((milestone/'data/processed/calibration_exclusions.json').read_text())
    assert not {x['episode'] for x in excluded}&{s['episode'] for s in segments}
    file=out/'causal_dataset.npz'
    np.savez_compressed(file,sequence=seq,geometry=geometry,curves=original['curves'],distance=original['distance'],dz=original['dz'],episode=original['episode'],split=original['split'],lab=np.array([s['lab'] for s in segments]),operator=np.array([s['operator'] for s in segments]),segment_index=np.arange(len(segments)),prefix_fractions=PREFIXES)
    report={'n_segments':len(segments),'source_processed_sha256':sha(source),'causal_dataset_sha256':sha(file),'causality_future_mutation_checks':causality_tests,'all_passed':True,'prefix_fractions':PREFIXES.tolist(),'primary_prefix_fraction':.5,'common_evaluation_phases':'51 through99 inclusive of101 point grid; same future samples for every prefix length','sequence_shape':list(seq.shape),'source_episode_npz_sha256':raw_hashes,'preparation_seconds':time.perf_counter()-started,'scope':['Source segments and weak labels frozen from milestone; no additional synthetic demonstrations.','Prefix positions use raw, past-only samples and zero-order hold. No centered smoothing, future interpolation or future hand pose enters the predictor.','The supplied task start/goal and normalized phase/horizon are oracle conditioning variables; future mutation tests hold those explicit inputs fixed.','Target trajectories retain milestone symmetric smoothing. Retrospective segmentation selects spans using whole-recording rules, so this tests forecasting within known transport spans, not online event detection.','All four preprocessing-calibration recordings remain excluded. Earlier calibration included test-domain operators.']}
    (out/'data_protocol.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='source_episode_npz_sha256'},indent=2));return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--milestone',type=Path,default=MILESTONE);a=p.parse_args();prepare(a.root,a.milestone)
