"""Frozen local future-motion prediction study; no test-driven tuning.

Train neural models jointly across prefix fractions. Select checkpoints using
only the primary50% prefix and common51-99% future horizon on validation labs.
All baseline hyperparameters are selected on validation recordings only.
"""
from pathlib import Path
import argparse,csv,hashlib,json,time,platform,sys
import numpy as np
import torch
from scipy.spatial.distance import cdist
from models import PrefixModel
from predict import canonical_predict
from prepare_data import ROOT,MILESTONE,sha

FOLDS={'wang':(['rl2','eth'],'song','wang'),'song':(['rl2','eth'],'wang','song'),
       'eth':(['rl2','wang'],'song','eth'),'rl2':(['eth','wang'],'song','rl2')}
PHASES=np.linspace(0,1,101,dtype='float32')
EVAL=np.arange(51,100)

def macro_mse(pred,target,d,episode):
    errors=(((pred[:,EVAL]-target[:,EVAL])*d[:,None,None])**2).sum(-1).mean(-1)
    return float(np.mean([errors[episode==g].mean() for g in np.unique(episode)]))

def recording_mses(pred,target,d,episode):
    errors=(((pred[:,EVAL]-target[:,EVAL])*d[:,None,None])**2).sum(-1).mean(-1)
    return {str(g):float(errors[episode==g].mean()) for g in np.unique(episode)}

def infer(model,seq,geo,device):
    parts=[];model.eval()
    with torch.no_grad():
        for start in range(0,len(seq),128):
            s=torch.as_tensor(seq[start:start+128],device=device);g=torch.as_tensor(geo[start:start+128],device=device)
            parts.append(model(s,g,torch.as_tensor(PHASES,device=device)).cpu().numpy())
    return np.concatenate(parts)

def connected_line(seq,geo):
    alpha=geo[:,2,None];u=(PHASES[None]-alpha)/(1-alpha)
    goal=np.c_[np.ones(len(geo)),np.zeros(len(geo)),geo[:,1]]
    return ((1-u[:,:,None])*seq[:,-1,None,:3]+u[:,:,None]*goal[:,None]).astype('float32')

def feature_matrix(seq,geo,last_only=False):
    if last_only:return np.c_[seq[:,-1,:3],geo]
    return np.c_[seq.reshape(len(seq),-1),geo]

def fit_baselines(a,tr,va,te,folder):
    q=a['curves'];d=a['distance'];ep=a['episode'];predictions={k:[] for k in ['connected_line','prefix_mean','prefix_ridge','last_point_ridge','prefix_knn']};selection={}
    for p,alpha in enumerate(a['prefix_fractions']):
        seq=a['sequence'][:,p];geo=a['geometry'][:,p];base=connected_line(seq,geo);res=(q-base).reshape(len(q),-1)
        predictions['connected_line'].append(base[te]);mean=res[tr].mean(0).reshape(101,3)
        predictions['prefix_mean'].append(base[te]+mean)
        for name,last in [('prefix_ridge',False),('last_point_ridge',True)]:
            x=feature_matrix(seq,geo,last);mu=x[tr].mean(0);std=x[tr].std(0);std=np.maximum(std,.001);z=(x-mu)/std
            weight=d[tr].astype(float)**2;wm=weight.sum();xm=(z[tr]*weight[:,None]).sum(0)/wm;ym=(res[tr]*weight[:,None]).sum(0)/wm
            xx=(z[tr]-xm)*np.sqrt(weight[:,None]);yy=(res[tr]-ym)*np.sqrt(weight[:,None]);U,S,Vt=np.linalg.svd(xx,full_matrices=False)
            best=None;trials=[]
            for ridge in [1e-4,.001,.01,.1,1.,10.,100.,1000.]:
                coef=(Vt.T*(S/(S*S+ridge)))@(U.T@yy)
                pv=base[va]+((z[va]-xm)@coef+ym).reshape(-1,101,3)
                score=macro_mse(pv,q[va],d[va],ep[va]);trials.append({'regularization':ridge,'validation_rmse_m':score**.5})
                if best is None or score<best[0]:best=(score,ridge,coef.copy())
            pred=base[te]+((z[te]-xm)@best[2]+ym).reshape(-1,101,3);predictions[name].append(pred.astype('float32'))
            selection[f'{name}_prefix{float(alpha):g}']={'chosen_regularization':best[1],'validation_grid':trials}
            np.savez_compressed(folder/f'{name}_p{p}.npz',feature_mean=mu,feature_std=std,weighted_xmean=xm,weighted_ymean=ym,coefficient=best[2])
        x=feature_matrix(seq,geo);mu=x[tr].mean(0);std=np.maximum(x[tr].std(0),.001);z=(x-mu)/std
        distances_v=cdist(z[va],z[tr]);distances_t=cdist(z[te],z[tr]);order_v=distances_v.argsort(1);order_t=distances_t.argsort(1);best=None;grid=[]
        for k in [1,3,5,10,20,50]:
            ids=order_v[:,:k];dd=np.take_along_axis(distances_v,ids,1);w=1/(dd+.1);w/=w.sum(1,keepdims=True)
            pv=base[va]+(res[tr][ids]*w[:,:,None]).sum(1).reshape(-1,101,3);score=macro_mse(pv,q[va],d[va],ep[va]);grid.append({'k':k,'validation_rmse_m':score**.5})
            if best is None or score<best[0]:best=(score,k)
        ids=order_t[:,:best[1]];dd=np.take_along_axis(distances_t,ids,1);w=1/(dd+.1);w/=w.sum(1,keepdims=True)
        predictions['prefix_knn'].append((base[te]+(res[tr][ids]*w[:,:,None]).sum(1).reshape(-1,101,3)).astype('float32'))
        selection[f'prefix_knn_prefix{float(alpha):g}']={'chosen_k':best[1],'validation_grid':grid}
    (folder/'baseline_selection.json').write_text(json.dumps(selection,indent=2))
    return {k:np.stack(v,axis=1) for k,v in predictions.items()},selection

def run(root=ROOT,fold_names=('wang',),steps=2500,seeds=(0,1,2)):
    root=Path(root).resolve();out=root/'results/learning';checkpoints=root/'checkpoints/learning';checkpoints.mkdir(parents=True,exist_ok=True)
    a=np.load(out/'causal_dataset.npz');device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(4)
    protocol={'folds':{k:FOLDS[k] for k in fold_names},'steps':steps,'batch_segments':128,'future_queries_per_segment':32,'seeds':list(seeds),'optimizer':'AdamW','learning_rate':.001,'weight_decay':.0001,'gradient_clip_norm':1.,'selection':'minimum recording-macro validation future MSE at50% prefix, phases51-99; evaluated step1 and every100','loss':'segment-uniform physical squared position error; prefix fraction sampled uniformly from0/10/25/50%;32 future phases sampled uniformly after that prefix','training_source':'Real EgoVerse motion only; no robot or synthetic demonstration targets','dataset_sha256':sha(out/'causal_dataset.npz'),'common_evaluation_phases':EVAL.tolist(),'primary_prefix_fraction':.5,'method_parameter_counts':{k:sum(p.numel() for p in PrefixModel(k).parameters()) for k in ['prefix_mlp','prefix_gru']},'test_status':'Follow-up evaluation on milestone recordings; not a newly untouched test collection. No model weights or baseline hyperparameters fit held-out fold recordings.','scope':'Forecast within known spans, known normalized phase, and supplied start/goal; not visual control or online event detection.'}
    (out/'frozen_protocol.json').write_text(json.dumps(protocol,indent=2))
    overall=time.perf_counter();all_runs=[]
    for fold in fold_names:
        train_labs,val_lab,test_lab=FOLDS[fold];tr=np.isin(a['lab'],train_labs);va=a['lab']==val_lab;te=a['lab']==test_lab
        for key in ['episode','operator']:
            groups=[set(a[key][m]) for m in [tr,va,te]];assert not any(groups[i]&groups[j] for i in range(3) for j in range(i+1,3)),key
        folder=out/fold;folder.mkdir(exist_ok=True);ckdir=checkpoints/fold;ckdir.mkdir(exist_ok=True)
        splitinfo={s:{'labs':sorted(set(a['lab'][m].tolist())),'segments':int(m.sum()),'recordings':len(set(a['episode'][m])),'operators':len(set(a['operator'][m]))} for s,m in [('train',tr),('validation',va),('test',te)]}
        (folder/'split.json').write_text(json.dumps(splitinfo,indent=2));runs=[];history=[];errors=[]
        seq=torch.tensor(a['sequence'][tr],device=device);geo=torch.tensor(a['geometry'][tr],device=device);q=torch.tensor(a['curves'][tr],device=device);d=torch.tensor(a['distance'][tr],device=device)
        for kind in ['prefix_mlp','prefix_gru']:
            for seed in seeds:
                torch.manual_seed(seed);np.random.seed(seed);model=PrefixModel(kind).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
                if device.type=='cuda':torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
                started=time.perf_counter();best=float('inf');best_state=None
                for step in range(1,steps+1):
                    model.train();ids=torch.randint(len(seq),(128,),device=device);p=torch.randint(4,(128,),device=device)
                    sg=seq[ids,p];gg=geo[ids,p];alpha=gg[:,2,None]
                    phase=alpha+(1-alpha)*torch.rand((128,32),device=device)
                    pos=phase*100;lo=pos.long().clamp(max=99);fraction=pos-lo;target=q[ids[:,None],lo]*(1-fraction[:,:,None])+q[ids[:,None],lo+1]*fraction[:,:,None]
                    pred=model(sg,gg,phase);loss=(((pred-target)*d[ids,None,None])**2).sum(-1).mean()
                    optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                    if step==1 or step%100==0 or step==steps:
                        pv=infer(model,a['sequence'][va,3],a['geometry'][va,3],device);pt=infer(model,a['sequence'][tr,3],a['geometry'][tr,3],device)
                        v=macro_mse(pv,a['curves'][va],a['distance'][va],a['episode'][va]);t=macro_mse(pt,a['curves'][tr],a['distance'][tr],a['episode'][tr])
                        history.append({'fold':fold,'method':kind,'seed':seed,'step':step,'train_macro_future_rmse_m':t**.5,'validation_macro_future_rmse_m':v**.5,'minibatch_mse_m2':float(loss.item())})
                        if v<best:best=v;best_step=step;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                if device.type=='cuda':torch.cuda.synchronize()
                elapsed=time.perf_counter()-started;model.load_state_dict(best_state);name=f'{kind}_seed{seed}'
                cp=ckdir/f'{name}.pt';torch.save({'state_dict':best_state,'kind':kind,'seed':seed,'best_step':best_step,'validation_mse_m2':best,'dataset_sha256':protocol['dataset_sha256'],'training_labs':train_labs,'validation_lab':val_lab,'test_lab':test_lab,'protocol':protocol},cp)
                weights={k:v.numpy() for k,v in best_state.items()};weights['model_kind']=np.array(kind);np.savez_compressed(ckdir/f'{name}.npz',**weights)
                # Export agreement is checked on validation inputs, before test inference.
                gpu_example=infer(model,a['sequence'][va,3][:5],a['geometry'][va,3][:5],device)
                reference=PrefixModel(kind).cpu();reference.load_state_dict(best_state)
                torch_example=infer(reference,a['sequence'][va,3][:5],a['geometry'][va,3][:5],torch.device('cpu'))
                numpy_example=np.stack([canonical_predict(s,g,PHASES,weights) for s,g in zip(a['sequence'][va,3][:5],a['geometry'][va,3][:5])])
                export_error=float(np.max(abs(numpy_example[:,EVAL]-torch_example[:,EVAL])));assert export_error<2e-5,export_error
                predictions=np.stack([infer(model,a['sequence'][te,p],a['geometry'][te,p],device) for p in range(4)],axis=1)
                np.savez_compressed(folder/f'{name}_predictions.npz',predictions=predictions,segment_indices=np.flatnonzero(te),prefix_fractions=a['prefix_fractions'])
                best_train=macro_mse(infer(model,a['sequence'][tr,3],a['geometry'][tr,3],device),a['curves'][tr],a['distance'][tr],a['episode'][tr])**.5
                row={'fold':fold,'method':kind,'seed':seed,'best_step':best_step,'training_wall_seconds_including_validation':elapsed,'train_macro_future_rmse_m_at_selected_checkpoint':best_train,'validation_macro_future_rmse_m':best**.5,'parameters':sum(v.numel() for v in model.parameters()),'peak_cuda_allocated_mib':torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else 0,'checkpoint_sha256':sha(cp),'numpy_export_max_error_normalized':export_error,'gpu_vs_cpu_reference_max_error_normalized':float(np.max(abs(gpu_example[:,EVAL]-torch_example[:,EVAL])))}
                runs.append(row);all_runs.append(row);print(json.dumps(row),flush=True)
                for p,alpha in enumerate(a['prefix_fractions']):
                    for recording,mse in recording_mses(predictions[:,p],a['curves'][te],a['distance'][te],a['episode'][te]).items():errors.append({'fold':fold,'method':kind,'seed':seed,'prefix_fraction':float(alpha),'recording':recording,'mse_m2':mse})
                (folder/'runs.json').write_text(json.dumps(runs,indent=2))
        base_started=time.perf_counter();baselines,selection=fit_baselines(a,tr,va,te,folder)
        if fold=='wang':
            # Existing frozen milestone models use this exact original train/val split.
            sys.path.insert(0,str(MILESTONE/'src'));from train import TrajectoryBC,inputs
            X=torch.tensor(inputs(a['distance'][te],a['dz'][te]))
            for method in ['direct_bc','endpoint_bc']:
                for seed in [0,1,2]:
                    c=torch.load(MILESTONE/'checkpoints'/f'{method}_seed{seed}.pt',map_location='cpu',weights_only=True);m=TrajectoryBC(method=='endpoint_bc');m.load_state_dict(c['state_dict']);m.eval()
                    with torch.no_grad():pred=m(X).numpy()
                    baseline_name='milestone_'+method;baselines[f'{baseline_name}_seed{seed}']=np.repeat(pred[:,None],4,axis=1)
        for name,predictions in baselines.items():
            np.savez_compressed(folder/f'{name}_predictions.npz',predictions=predictions,segment_indices=np.flatnonzero(te),prefix_fractions=a['prefix_fractions'])
            if name.startswith('milestone_'):method,seed=name.rsplit('_seed',1);seed=int(seed)
            else:method=name;seed=-1
            for p,alpha in enumerate(a['prefix_fractions']):
                for recording,mse in recording_mses(predictions[:,p],a['curves'][te],a['distance'][te],a['episode'][te]).items():errors.append({'fold':fold,'method':method,'seed':seed,'prefix_fraction':float(alpha),'recording':recording,'mse_m2':mse})
        with (folder/'recording_errors.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(errors[0]));w.writeheader();w.writerows(errors)
        with (folder/'training_history.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
        (folder/'complete.json').write_text(json.dumps({'complete':True,'runs':len(runs),'baseline_fit_evaluation_seconds':time.perf_counter()-base_started,'held_out_lab':test_lab},indent=2))
        if fold=='wang':
            # Select family by validation average across training seeds; deploy prespecified seed0.
            family=min(['prefix_mlp','prefix_gru'],key=lambda k:np.mean([r['validation_macro_future_rmse_m']**2 for r in runs if r['method']==k]))
            deployment={'family_selected_by_validation':family,'seed':0,'checkpoint':str((ckdir/f'{family}_seed0.npz').relative_to(root)),'sha256':sha(ckdir/f'{family}_seed0.npz'),'selection':'Family minimizes mean validation MSE across three seeds; seed0 prespecified. No test or simulator outcome selects deployment.','interface':'src/learning/predict.py:predict_remaining','observed_prefix_fraction':.5}
            (out/'deployment.json').write_text(json.dumps(deployment,indent=2));print('DEPLOYMENT_READY '+json.dumps(deployment),flush=True)
    summary={'complete':True,'device':str(device),'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None,'torch_version':torch.__version__,'python':platform.python_version(),'total_wall_seconds':time.perf_counter()-overall,'runs':all_runs,'folds':list(fold_names),'data_sha256':protocol['dataset_sha256']}
    (out/'compute_summary.json').write_text(json.dumps(summary,indent=2));return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--folds',nargs='+',default=['wang','song','eth','rl2'],choices=list(FOLDS));p.add_argument('--steps',type=int,default=2500);a=p.parse_args();run(a.root,a.folds,a.steps)
