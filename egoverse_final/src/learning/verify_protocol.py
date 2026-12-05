"""Read-only verification of split isolation, saved predictions and deployment."""
from pathlib import Path
import argparse,csv,json,hashlib
import numpy as np
import torch
from models import PrefixModel
from predict import canonical_predict,predict_remaining,causal_tokens
from prepare_data import ROOT,MILESTONE,sha

def verify(root=ROOT):
    torch.set_num_threads(4)
    root=Path(root);out=root/'results/learning';data=np.load(out/'causal_dataset.npz');protocol=json.loads((out/'frozen_protocol.json').read_text());checks={};runs=[]
    checks['original_milestone_data_hash_unchanged']=sha(MILESTONE/'data/processed/motions.npz')==json.loads((out/'data_protocol.json').read_text())['source_processed_sha256']
    checks['causal_dataset_hash_matches_frozen_protocol']=sha(out/'causal_dataset.npz')==protocol['dataset_sha256']
    checks['all_future_mutation_checks_passed']=json.loads((out/'data_protocol.json').read_text())['causality_future_mutation_checks']==4*len(data['curves'])
    for fold,(train_labs,val_lab,test_lab) in protocol['folds'].items():
        tr=np.isin(data['lab'],train_labs);va=data['lab']==val_lab;te=data['lab']==test_lab
        for key in ['episode','operator']:
            groups=[set(data[key][mask]) for mask in [tr,va,te]]
            checks[f'{fold}_{key}_disjoint']=not any(groups[i]&groups[j] for i in range(3) for j in range(i+1,3))
        history=list(csv.DictReader((out/fold/'training_history.csv').open()))
        for kind in ['prefix_mlp','prefix_gru']:
            for seed in [0,1,2]:
                cp=root/'checkpoints/learning'/fold/f'{kind}_seed{seed}.pt';c=torch.load(cp,map_location='cpu',weights_only=True)
                model=PrefixModel(kind);model.load_state_dict(c['state_dict']);model.eval()
                rows=[r for r in history if r['method']==kind and int(r['seed'])==seed];best=min(rows,key=lambda r:float(r['validation_macro_future_rmse_m']))
                pred=np.load(out/fold/f'{kind}_seed{seed}_predictions.npz');indices=pred['segment_indices'];weights=dict(np.load(cp.with_suffix('.npz')))
                sample=indices[:min(5,len(indices))];maxdiff=0.;boundary_error=0.
                for p,alpha in enumerate(data['prefix_fractions']):
                    for index in sample:
                        phases=np.linspace(float(alpha),1,101,dtype='float32');s=data['sequence'][index,p];g=data['geometry'][index,p]
                        with torch.no_grad():reference=model(torch.tensor(s[None]),torch.tensor(g[None]),torch.tensor(phases)).numpy()[0]
                        actual=canonical_predict(s,g,phases,weights);maxdiff=max(maxdiff,float(abs(reference-actual).max()))
                        boundary_error=max(boundary_error,float(abs(actual[0]-s[-1,:3]).max()),float(abs(actual[-1]-[1,0,g[1]]).max()))
                record={'fold':fold,'method':kind,'seed':seed,'checks':{'checkpoint_data_hash_matches':c['dataset_sha256']==protocol['dataset_sha256'],'checkpoint_selected_from_validation_only':int(best['step'])==c['best_step'],'test_prediction_indices_exact':np.array_equal(indices,np.flatnonzero(te)),'all_four_prefix_conditions_present':pred['predictions'].shape==(int(te.sum()),4,101,3),'numpy_cpu_export_parity':maxdiff<2e-5,'hard_boundaries_hold':boundary_error<1e-5},'numpy_cpu_max_error_normalized':maxdiff,'max_boundary_error_normalized':boundary_error,'checkpoint_sha256':sha(cp)};runs.append(record)
    deployment=json.loads((out/'deployment.json').read_text());deployment['checkpoint']=deployment['checkpoint'].replace('\\','/');primary=json.loads((out/'wang/runs.json').read_text());chosen=min(['prefix_mlp','prefix_gru'],key=lambda k:np.mean([r['validation_macro_future_rmse_m']**2 for r in primary if r['method']==k]));checks['deployment_family_validation_only']=chosen==deployment['family_selected_by_validation'] and deployment['seed']==0
    checks['deployment_checkpoint_hash_matches']=sha(root/deployment['checkpoint'])==deployment['sha256']
    # Exogenous future hand samples must not affect the online adapter's result.
    i=int(np.flatnonzero(data['split']=='val')[0]);s=data['sequence'][i,3];d=float(data['distance'][i]);start=np.array([.45,-.2,.025]);goal=start+[d,0,d*float(data['dz'][i])]
    xyz=start+s[:,:3]*d;phase=s[:,3];future=np.vstack([xyz,[[900,900,900]]]);times=np.r_[phase,.8]
    one=predict_remaining(xyz,phase,start,goal,root/deployment['checkpoint']);two=predict_remaining(future,times,start,goal,root/deployment['checkpoint']);checks['online_future_observation_invariance']=np.array_equal(one,two)
    failed=[k for k,v in checks.items() if not v]
    for r in runs:failed.extend(f"{r['fold']}/{r['method']}/{r['seed']}/{k}" for k,v in r['checks'].items() if not v)
    report={'passed':not failed,'failed_invariants':failed,'checks':checks,'runs':runs,'limitations':['Known start/goal and known normalized horizon are explicit oracle inputs; this is not online event detection.','Calibration and earlier milestone evaluations exposed the task domain. Final comparisons are follow-up experiments, not a fresh blinded population test.','Predictions stored before their observed prefix boundary are extrapolated decoder values and are not forecasts; analyze only valid future phases.','Bootstrap recording units condition on the operators represented in each held-out lab.']}
    (out/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='runs'},indent=2));return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);report=verify(p.parse_args().root)
    if not report['passed']:raise SystemExit(1)
