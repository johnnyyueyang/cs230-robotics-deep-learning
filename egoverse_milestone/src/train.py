"""Fit budget-sized trajectory BC on real EgoVerse motion; evaluate held-out labs.

Both networks receive identical phase, horizontal start-goal distance and relative
goal height. Start/goal coordinates are oracle task inputs, not estimated from RGB.
The structured model enforces endpoint constraints; this is not learned endpoint
accuracy. Interior trajectory error and simple non-neural controls are reported.
"""
from pathlib import Path
import argparse, csv, json, time, platform, hashlib
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]

class TrajectoryBC(nn.Module):
    def __init__(self, structured=False, width=128):
        super().__init__(); self.structured=structured
        self.net=nn.Sequential(nn.Linear(3,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,3))
    def forward(self,x):
        y=self.net(x)
        if self.structured:
            t=x[...,0:1]; line=torch.cat((t,torch.zeros_like(t),t*x[...,2:3]),dim=-1)
            y=line+4*t*(1-t)*y
        return y

def inputs(distance,dz,n=101):
    t=np.broadcast_to(np.linspace(0,1,n,dtype='float32'),(len(distance),n))
    return np.stack((t,np.broadcast_to(distance[:,None],t.shape),np.broadcast_to(dz[:,None],t.shape)),-1).astype('float32')

def line_prediction(x):
    return np.stack((x[...,0],np.zeros(x.shape[:-1]),x[...,0]*x[...,2]),-1)

def metrics(pred,y,distance):
    e=(pred-y)*distance[:,None,None]; sq=(e**2).sum(-1)
    return dict(rmse_m=float(np.sqrt(sq.mean())),interior_rmse_m=float(np.sqrt(sq[:,1:-1].mean())),
                endpoint_error_m=float(np.linalg.norm(e[:,-1],axis=-1).mean()),
                start_error_m=float(np.linalg.norm(e[:,0],axis=-1).mean()))

def cluster_interval(pred,y,distance,episode,seed=1234):
    sq=(((pred[:,1:-1]-y[:,1:-1])*distance[:,None,None])**2).sum(-1).mean(-1)
    groups=np.unique(episode); group_values=np.array([sq[episode==g].mean() for g in groups])
    rng=np.random.default_rng(seed); draws=rng.choice(group_values,(3000,len(groups)),replace=True)
    ci=np.percentile(np.sqrt(draws.mean(1)),[2.5,97.5])
    return dict(recording_macro_interior_rmse_m=float(np.sqrt(group_values.mean())),
                recording_bootstrap_95ci_m=ci.tolist(),independent_recordings=len(groups))

def train(root=ROOT,steps=3000,seeds=(0,1,2),batch=4096):
    began=time.perf_counter(); results=root/'results'; ckpts=root/'checkpoints'
    results.mkdir(exist_ok=True);ckpts.mkdir(exist_ok=True)
    a=np.load(root/'data/processed/motions.npz'); q=a['curves'];d=a['distance'];dz=a['dz'];split=a['split'];ep=a['episode']
    data_sha=hashlib.sha256((root/'data/processed/motions.npz').read_bytes()).hexdigest()
    assert np.isfinite(q).all() and np.isfinite(d).all() and np.isfinite(dz).all()
    assert np.all(d>0) and set(split)=={'train','val','test'}
    for s in ['train','val','test']: assert np.any(split==s),f'Empty {s}'
    for s,t in [('train','val'),('train','test'),('val','test')]:
        assert not set(ep[split==s])&set(ep[split==t]),'Episode leakage'
    X=inputs(d,dz); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    tr=split=='train';va=split=='val';te=split=='test'
    train_x=torch.tensor(X[tr].reshape(-1,3),device=device);train_y=torch.tensor(q[tr].reshape(-1,3),device=device)
    train_d=torch.tensor(np.repeat(d[tr],q.shape[1]),device=device)
    val_x=torch.tensor(X[va],device=device);val_y=torch.tensor(q[va],device=device);val_d=torch.tensor(d[va,None,None],device=device)
    val_groups=np.unique(ep[va]);val_weights=np.array([1./np.sum(ep[va]==e)/len(val_groups) for e in ep[va]],dtype='float32')
    val_weights=torch.tensor(val_weights,device=device)
    histories=[]; runs=[]; all_errors=[]; preds={}
    mean_residual=(q[tr]-line_prediction(X[tr])).mean(0).astype('float32')
    np.savez_compressed(ckpts/'mean_residual.npz',residual=mean_residual)
    for method in ['direct_bc','endpoint_bc']:
        for seed in seeds:
            torch.manual_seed(seed);np.random.seed(seed)
            model=TrajectoryBC(structured=method=='endpoint_bc').to(device)
            opt=torch.optim.Adam(model.parameters(),lr=1e-3)
            best=float('inf');best_state=None; best_step=0
            if device.type=='cuda': torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            started=time.perf_counter()
            for step in range(1,steps+1):
                model.train();ids=torch.randint(len(train_x),(batch,),device=device)
                pred=model(train_x[ids]);loss=(((pred-train_y[ids])*train_d[ids,None])**2).sum(-1).mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step==1 or step%100==0 or step==steps:
                    model.eval()
                    with torch.no_grad():
                        vpred=model(val_x);segment_mse=(((vpred[:,1:-1]-val_y[:,1:-1])*val_d)**2).sum(-1).mean(-1)
                        vloss=(segment_mse*val_weights).sum().item()
                    histories.append(dict(method=method,seed=seed,step=step,training_mse_m2=loss.item(),validation_interior_rmse_m=vloss**.5))
                    if vloss<best:
                        best=vloss;best_step=step;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if device.type=='cuda':torch.cuda.synchronize()
            elapsed=time.perf_counter()-started
            model.load_state_dict(best_state);model.eval()
            torch.save(dict(state_dict=best_state,method=method,seed=seed,best_step=best_step,steps=steps,width=128,
                            processed_data_sha256=data_sha,
                            input_features=['phase','distance_m','dz_over_distance'],train_source='EgoVerse human 3D hand motions'),ckpts/f'{method}_seed{seed}.pt')
            with torch.no_grad(): testpred=model(torch.tensor(X[te],device=device)).cpu().numpy()
            preds[f'{method}_seed{seed}']=testpred
            result=dict(method=method,seed=seed,best_step=best_step,training_steps=steps,training_seconds=elapsed,
                        validation_interior_rmse_m=best**.5,parameters=sum(p.numel() for p in model.parameters()),
                        peak_cuda_allocated_mb=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else 0,
                        peak_cuda_reserved_mb=torch.cuda.max_memory_reserved()/2**20 if device.type=='cuda' else 0,
                        **metrics(testpred,q[te],d[te]),**cluster_interval(testpred,q[te],d[te],ep[te]))
            runs.append(result);print(json.dumps(result),flush=True)
            for i,idx in enumerate(np.flatnonzero(te)):
                all_errors.append(dict(method=method,seed=seed,segment_index=int(idx),episode=str(ep[idx]),
                                       interior_mse_m2=float((((testpred[i,1:-1]-q[idx,1:-1])*d[idx])**2).sum(-1).mean())))
    for name,pred in [('straight_line',line_prediction(X[te])),('mean_residual',line_prediction(X[te])+mean_residual)]:
        preds[name]=pred
        runs.append(dict(method=name,seed=None,training_seconds=None,fitting_timed=False,
                         timing_note='No gradient optimization; mean fitting was not separately timed.',
                         **metrics(pred,q[te],d[te]),**cluster_interval(pred,q[te],d[te],ep[te])))
        for i,idx in enumerate(np.flatnonzero(te)):
            all_errors.append(dict(method=name,seed='',segment_index=int(idx),episode=str(ep[idx]),
                                   interior_mse_m2=float((((pred[i,1:-1]-q[idx,1:-1])*d[idx])**2).sum(-1).mean())))
    summary=dict(device=str(device),gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,
                 processed_data_sha256=data_sha,
                 torch_version=torch.__version__,python=platform.python_version(),steps=steps,batch_size=batch,
                 seeds=list(seeds),optimizer='Adam',learning_rate=.001,loss='mean squared Euclidean waypoint error in meters squared',
                 selection='Lowest recording-macro validation interior RMSE at evaluation checkpoints. Test never selects checkpoints.',
                 source='Only real EgoVerse human motion targets; no simulator demonstrations used to train.',
                 total_wall_seconds=time.perf_counter()-began,runs=runs)
    (results/'training_metrics.json').write_text(json.dumps(summary,indent=2))
    np.savez_compressed(results/'heldout_predictions.npz',target=q[te],distance=d[te],episode=ep[te],**preds)
    for file,rows in [('training_history.csv',histories),('heldout_segment_errors.csv',all_errors)]:
        with (results/file).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);p.add_argument('--batch',type=int,default=4096)
    a=p.parse_args();train(a.root,a.steps,a.seeds,a.batch)
