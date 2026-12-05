"""Freeze new paired scenes and unchanged milestone endpoint policy predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[2]

class TrajectoryBC(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(3,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,3))
    def forward(self,x):
        t=x[...,0:1]
        return torch.cat([t,torch.zeros_like(t),t*x[...,2:3]],dim=-1)+4*t*(1-t)*self.net(x)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--milestone',type=Path,default=ROOT.parent/'egoverse_milestone')
    args=parser.parse_args()
    out=ROOT/'results/sim/inputs';out.mkdir(parents=True,exist_ok=True)
    cpdir=out/'source_checkpoints';cpdir.mkdir(exist_ok=True)
    for name in ['endpoint_bc_seed0.pt','mean_residual.npz']:
        shutil.copy2(args.milestone/'checkpoints'/name,cpdir/name)
    cp=cpdir/'endpoint_bc_seed0.pt'
    checkpoint=torch.load(cp,map_location='cpu',weights_only=True)
    model=TrajectoryBC();model.load_state_dict(checkpoint['state_dict']);model.eval()
    metadata=[]
    for split,n,seed in [('development',8,2026120401),('test',60,2026120402)]:
        rng=np.random.default_rng(seed)
        starts=np.c_[rng.uniform(.40,.55,n),rng.uniform(-.24,-.08,n),np.full(n,.025)].astype('float32')
        goals=np.c_[rng.uniform(.42,.52,n),rng.uniform(.14,.24,n),np.full(n,.10)].astype('float32')
        magnitudes=np.resize(np.array([.08,.12,.16]),n);rng.shuffle(magnitudes)
        angle=rng.uniform(0,.45,n);sign=rng.choice([-1.,1.],n)
        shifts=np.c_[sign*magnitudes*np.cos(angle),magnitudes*np.sin(angle),np.zeros(n)].astype('float32')
        displacement=goals-starts;distance=np.linalg.norm(displacement[:,:2],axis=1)
        dz=displacement[:,2]/distance
        t=np.broadcast_to(np.linspace(0,1,101,dtype='float32'),(n,101))
        features=np.stack([t,np.broadcast_to(distance[:,None],t.shape),np.broadcast_to(dz[:,None],t.shape)],-1).astype('float32')
        with torch.no_grad():normalized=model(torch.from_numpy(features)).numpy()
        ux=np.c_[displacement[:,:2]/distance[:,None],np.zeros(n)]
        uy=np.c_[-ux[:,1],ux[:,0],np.zeros(n)]
        rotation=np.stack([ux,uy,np.broadcast_to([0,0,1],(n,3))],axis=-1)
        paths=starts[:,None,:]+np.einsum('nij,ntj->nti',rotation,normalized)*distance[:,None,None]
        file=out/f'{split}.npz'
        np.savez_compressed(file,paths=paths.astype('float32'),starts=starts,goals=goals,
            shifts=shifts,shift_magnitudes=magnitudes,trial_ids=np.arange(n),scene_seed=seed,split=split)
        metadata.append({'split':split,'scenes':n,'seed':seed,'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
            'minimum_path_z_m':float(paths[:,:,2].min()),'maximum_path_z_m':float(paths[:,:,2].max()),
            'final_goal_min_xyz':(goals+shifts).min(0).tolist(),'final_goal_max_xyz':(goals+shifts).max(0).tolist()})
    protocol={'version':1,'scenes':metadata,'source_endpoint_checkpoint_sha256':hashlib.sha256(cp.read_bytes()).hexdigest(),
      'source_training_data_sha256':checkpoint['processed_data_sha256'],
      'source_mean_residual_sha256':hashlib.sha256((cpdir/'mean_residual.npz').read_bytes()).hexdigest(),
      'physics_dt':1/240,'transport_duration_s':4.,'shift_transport_time_s':2.,
      'perturbation':'Instantaneous external repositioning of static bin at half transport. No cube state edits within episodes. Lateral shift with nonnegative forward component; three balanced test magnitudes8/12/16cm.',
      'development_use':'Implementation, timing and contact-clearance checks only. Parameters frozen before test; no test-driven tuning.',
      'controller_methods':['nominal_reference','frozen','abrupt_switch','smooth_correction','line_replan','mean_replan','prefix_replan','vision_smooth'],
      'observation_scope':'Oracle initial start/goal and robot state. At event, oracle updated bin position except vision_smooth. Prefix model additionally receives causal measured TCP prefix. Scripted approach/grasp/release and IK shared.',
      'success':'Lift max cube-center z>0.075m, final center within0.065m of actual bin goal on both axes, finalz in(0.022,0.065)m, speed<0.08m/s.',
      'target_continuity':'First post-event command minus pre-event command and commanded velocity finite difference; physical peak speed/acceleration and tracking reported separately.',
      'methods_not_new_training_seeds':'Original endpointBC seed0 is frozen throughout these experiments. New prefix-model validation selects its own model separately.'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2));print(json.dumps(protocol,indent=2))

if __name__=='__main__':main()
