"""Freeze independent correction-study scenes and input-path-only runner adapters."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from export_scenes import TrajectoryBC

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/sim/inputs_corrected'


def main():
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir(parents=True)
    cp=ROOT/'results/sim/inputs/source_checkpoints/endpoint_bc_seed0.pt'
    checkpoint=torch.load(cp,map_location='cpu',weights_only=True)
    model=TrajectoryBC();model.load_state_dict(checkpoint['state_dict']);model.eval()
    n=60;seed=2026120412;rng=np.random.default_rng(seed)
    starts=np.c_[rng.uniform(.40,.55,n),rng.uniform(-.24,-.08,n),np.full(n,.025)].astype('float32')
    goals=np.c_[rng.uniform(.42,.52,n),rng.uniform(.14,.24,n),np.full(n,.10)].astype('float32')
    magnitudes=np.resize(np.array([.08,.12,.16]),n);rng.shuffle(magnitudes)
    angle=rng.uniform(0,.45,n);sign=rng.choice([-1.,1.],n)
    shifts=np.c_[sign*magnitudes*np.cos(angle),magnitudes*np.sin(angle),np.zeros(n)].astype('float32')
    displacement=goals-starts;distance=np.linalg.norm(displacement[:,:2],axis=1);dz=displacement[:,2]/distance
    t=np.broadcast_to(np.linspace(0,1,101,dtype='float32'),(n,101))
    features=np.stack([t,np.broadcast_to(distance[:,None],t.shape),np.broadcast_to(dz[:,None],t.shape)],-1).astype('float32')
    with torch.no_grad():normalized=model(torch.from_numpy(features)).numpy()
    ux=np.c_[displacement[:,:2]/distance[:,None],np.zeros(n)];uy=np.c_[-ux[:,1],ux[:,0],np.zeros(n)]
    rotation=np.stack([ux,uy,np.broadcast_to([0,0,1],(n,3))],axis=-1)
    paths=starts[:,None,:]+np.einsum('nij,ntj->nti',rotation,normalized)*distance[:,None,None]
    file=OUT/'test.npz'
    np.savez_compressed(file,paths=paths.astype('float32'),starts=starts,goals=goals,shifts=shifts,shift_magnitudes=magnitudes,trial_ids=np.arange(n),scene_seed=seed,split='test')
    protocol={'scene_seed':seed,'independent_scenes':n,'input_sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'source_endpoint_checkpoint_sha256':hashlib.sha256(cp.read_bytes()).hexdigest(),'conditions':['frozen','oracle_smooth','static_mild_clean','corrected4800_mild_clean','static_broad_clean','corrected4800_broad_clean','static_broad_hue','corrected4800_broad_hue'],'total_rollouts':480,'selection':'Vision model fits/checkpoint epochs selected using corrected held-pose validation only; fresh test scenes/images excluded. Seed0 fixed for physical deployment. Same update budget and architecture for static/corrected comparisons.','controller':'All vision conditions use identical smooth_correction controller; only goal estimate changes. Original endpoint path and all physics parameters remain frozen.','source_preservation':'Original frozen runner and datasets unchanged; new runner adapts input/output locations only.','camera_transform':'Hue conditions apply global HSV hue+1/3 to sensor image; physical objects do not change.','physical_scope':'Actual collision grasp/release with no cube state writes after episode boundary; external bin shift at2s transport.','scene0_video_preselection':0}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    src=Path(__file__).parent
    pairs=[]
    original=src/'run_dynamic_final.py';text=original.read_text()
    adapted=text.replace("BASE/'results/sim/inputs'/f'{args.split}.npz'","BASE/'results/sim/inputs_corrected'/f'{args.split}.npz'")
    adapted=adapted.replace("BASE/'results/sim'/args.split","BASE/'results/sim/corrected_reproduced'/args.split")
    assert adapted!=text
    dest=src/'run_dynamic_corrected.py';dest.write_text(adapted);pairs.append((original,dest))
    original=src/'run_experiment.py';text=original.read_text()
    adapted=text.replace("'run_dynamic_final.py'","'run_dynamic_corrected.py'").replace("ROOT/'results/sim/reproduced'/args.split","ROOT/'results/sim/corrected_reproduced'/args.split")
    dest=src/'run_experiment_corrected.py';dest.write_text(adapted);pairs.append((original,dest))
    original=src/'analyze_dynamic.py';text=original.read_text()
    adapted=text.replace("ROOT/'results/sim/inputs'/f'{args.split}.npz'","ROOT/'results/sim/inputs_corrected'/f'{args.split}.npz'")
    dest=src/'analyze_corrected.py';dest.write_text(adapted);pairs.append((original,dest))
    manifest=[{'original':a.name,'original_sha256':hashlib.sha256(a.read_bytes()).hexdigest(),'adapted':b.name,'adapted_sha256':hashlib.sha256(b.read_bytes()).hexdigest()} for a,b in pairs]
    (OUT/'adapter_provenance.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(protocol,indent=2))


if __name__=='__main__':main()
