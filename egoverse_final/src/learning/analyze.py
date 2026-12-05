"""Recording-paired uncertainty, diagnostics and figures for completed folds."""
from pathlib import Path
import argparse,csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare_data import ROOT

NAMES={'prefix_gru':'Prefix GRU','prefix_mlp':'Prefix MLP','prefix_ridge':'Prefix ridge','last_point_ridge':'Last-point ridge','prefix_knn':'Prefix kNN','connected_line':'Current-to-goal line','prefix_mean':'Mean residual + prefix','milestone_direct_bc':'Milestone direct BC','milestone_endpoint_bc':'Milestone endpoint BC'}
COLORS={'prefix_gru':'#167d9a','prefix_mlp':'#d66d3e','prefix_ridge':'#7663a9','connected_line':'#7a858d','prefix_knn':'#53914f','last_point_ridge':'#ae9265'}

def aggregate(rows,method,alpha):
    selected=[r for r in rows if r['method']==method and abs(float(r['prefix_fraction'])-alpha)<1e-6]
    ids=sorted({r['recording'] for r in selected})
    return ids,np.array([np.mean([float(r['mse_m2']) for r in selected if r['recording']==eid]) for eid in ids])

def compact_primary_figure(root=ROOT):
    root=Path(root);out=root/'results/learning';fig=out/'figures';fig.mkdir(exist_ok=True)
    rows=list(csv.DictReader((out/'wang/recording_errors.csv').open()));history=list(csv.DictReader((out/'wang/training_history.csv').open()))
    with plt.rc_context({'font.size':7,'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':8,'legend.fontsize':6}):
        f,axes=plt.subplots(1,3,figsize=(6.5,2.1),gridspec_kw={'width_ratios':[1.25,1,1]})
        for method in ['prefix_mlp','prefix_gru','prefix_ridge','connected_line']:
            values=[100*np.sqrt(aggregate(rows,method,a)[1].mean()) for a in [0,.1,.25,.5]]
            axes[0].plot([0,10,25,50],values,'o-',ms=2.5,lw=1,label=NAMES[method].replace('Current-to-goal line','Linear'),color=COLORS[method])
        axes[0].set_title('(a) Same future horizon');axes[0].set_xlabel('Observed prefix (%)');axes[0].set_ylabel('Future RMSE (cm)');axes[0].legend(loc='lower left',frameon=False)
        for ax,method,label in zip(axes[1:],['prefix_mlp','prefix_gru'],['(b) MLP fit','(c) GRU fit']):
            selected=[r for r in history if r['method']==method];steps=sorted({int(r['step']) for r in selected})
            for key,name,color in [('train_macro_future_rmse_m','Train','#167d9a'),('validation_macro_future_rmse_m','Validation','#d66d3e')]:
                values=np.array([[float(next(r[key] for r in selected if int(r['step'])==step and int(r['seed'])==seed))*100 for step in steps] for seed in [0,1,2]])
                ax.plot(steps,np.sqrt((values**2).mean(0)),label=name,color=color,lw=1);ax.fill_between(steps,values.min(0),values.max(0),color=color,alpha=.15)
            ax.set_title(label);ax.set_xlabel('Updates');ax.set_ylim(1.8,6);ax.set_yticks([2,3,4,5,6]);ax.legend(frameon=False)
        f.tight_layout(pad=.6,w_pad=.6);f.savefig(fig/'main_learning_figure.png',dpi=240);f.savefig(fig/'main_learning_figure.pdf');plt.close(f)
    (fig/'main_learning_figure_caption.txt').write_text('All errors use recording-macro squared Euclidean error before square root on phases51–99%. (a) Wang held-out predictions, averaging seed MSE inside each recording; all prefix lengths share identical future targets. (b,c) Comparable full training/validation recording-macro errors at50% prefix; curves aggregate three seeds and shading spans their range, not a confidence interval. Checkpoints selected by validation error; final updates need not be selected.')

def analyze(root=ROOT):
    root=Path(root);out=root/'results/learning';fig=out/'figures';fig.mkdir(exist_ok=True)
    protocol=json.loads((out/'frozen_protocol.json').read_text());folds=list(protocol['folds'])
    if not all((out/f/'complete.json').exists() for f in folds):raise RuntimeError('All prespecified folds must complete before final analysis.')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    summary={'scope':'Exploratory follow-up on fixed EgoVerse motion segments. Test labels never fit weights or select hyperparameters, but milestone results on these recordings were known.','bootstrap_unit':'recording within held-out lab; average seed-specific MSE inside each recording before resampling','bootstrap_resamples':10000,'bootstrap_seed':20261204,'common_future_phases':[51,99],'prefix_fractions':[0,.1,.25,.5],'folds':{},'multiple_comparisons':'No family-wise adjustment; report effect sizes and paired intervals as exploratory comparisons.','cross_lab_scope':'Report each held-out lab separately. No IID pooled confidence interval across labs/operators.'}
    rng=np.random.default_rng(20261204);raw={}
    for fold in folds:
        folder=out/fold;rows=list(csv.DictReader((folder/'recording_errors.csv').open()));raw[fold]=rows;methods=sorted({r['method'] for r in rows});n=len(set(r['recording'] for r in rows));draws=rng.integers(0,n,(10000,n));stats={}
        for method in methods:
            stats[method]={}
            for alpha in [0,.1,.25,.5]:
                ids,values=aggregate(rows,method,alpha);sampled=np.sqrt(values[draws].mean(1))
                stats[method][str(alpha)]={'recording_macro_future_rmse_m':float(np.sqrt(values.mean())),'bootstrap95_m':np.percentile(sampled,[2.5,97.5]).tolist(),'recordings':n,'seed_count':len({r['seed'] for r in rows if r['method']==method})}
        comparisons={}
        chosen=json.loads((out/'deployment.json').read_text())['family_selected_by_validation']
        pairs=[('prefix_gru',.5,'prefix_mlp',.5),(chosen,.5,'prefix_ridge',.5),(chosen,.5,'last_point_ridge',.5),(chosen,.5,'prefix_knn',.5),(chosen,.5,'connected_line',.5),(chosen,.5,chosen,0.)]
        if fold=='wang':pairs+=[(chosen,.5,'milestone_endpoint_bc',.5),(chosen,.5,'milestone_direct_bc',.5)]
        for m,a,b,c in pairs:
            ida,x=aggregate(rows,m,a);idb,y=aggregate(rows,b,c);assert ida==idb
            delta=np.sqrt(x[draws].mean(1))-np.sqrt(y[draws].mean(1));key=f'{m}@{a:g}_minus_{b}@{c:g}'
            comparisons[key]={'difference_m':float(np.sqrt(x.mean())-np.sqrt(y.mean())),'paired_recording_bootstrap95_m':np.percentile(delta,[2.5,97.5]).tolist()}
        summary['folds'][fold]={'split':json.loads((folder/'split.json').read_text()),'methods':stats,'paired_comparisons':comparisons,'runs':json.loads((folder/'runs.json').read_text())}
    (out/'analysis.json').write_text(json.dumps(summary,indent=2))
    compact_primary_figure(root)
    # Primary comparison: every method forecasts the same unseen future samples.
    order=['milestone_direct_bc','milestone_endpoint_bc','connected_line','prefix_mean','last_point_ridge','prefix_ridge','prefix_knn','prefix_mlp','prefix_gru']
    stats=summary['folds']['wang']['methods'];means=np.array([stats[m]['0.5']['recording_macro_future_rmse_m']*100 for m in order]);ci=np.array([stats[m]['0.5']['bootstrap95_m'] for m in order])*100
    f,ax=plt.subplots(figsize=(7.2,4.2));ax.barh(np.arange(len(order)),means,color=[COLORS.get(m,'#b6bcc4') for m in order]);ax.errorbar(means,np.arange(len(order)),xerr=np.stack([means-ci[:,0],ci[:,1]-means]),fmt='none',ecolor='#333333',capsize=3)
    ax.set_yticks(np.arange(len(order)),[NAMES[m] for m in order]);ax.invert_yaxis();ax.set_xlabel('Future 3D position RMSE (cm), phases 51–99%');ax.set_title('Held-out Wang lab: 50% observed prefix');f.tight_layout();f.savefig(fig/'primary_future_error.png');plt.close(f)
    f,ax=plt.subplots(figsize=(6.4,3.7))
    for method in ['prefix_gru','prefix_mlp','prefix_ridge','connected_line']:
        values=[stats[method][str(a)]['recording_macro_future_rmse_m']*100 for a in [0,.1,.25,.5]]
        ax.plot([0,10,25,50],values,'o-',label=NAMES[method],color=COLORS[method])
    ax.set_xlabel('Observed prefix (% of known transport duration)');ax.set_ylabel('Future RMSE (cm)');ax.set_title('Same future phases (51–99%) at every prefix length');ax.legend(fontsize=8);f.tight_layout();f.savefig(fig/'prefix_length_ablation.png');plt.close(f)
    f,axes=plt.subplots(1,2,figsize=(9,3.4),sharey=True);history=list(csv.DictReader((out/'wang/training_history.csv').open()))
    for ax,method in zip(axes,['prefix_mlp','prefix_gru']):
        rows=[r for r in history if r['method']==method];steps=sorted({int(r['step']) for r in rows})
        for key,label,color in [('train_macro_future_rmse_m','Training','#167d9a'),('validation_macro_future_rmse_m','Validation','#d66d3e')]:
            value=np.array([[float(next(r[key] for r in rows if int(r['step'])==step and int(r['seed'])==seed))*100 for step in steps] for seed in [0,1,2]])
            ax.plot(steps,value.mean(0),label=label,color=color);ax.fill_between(steps,value.min(0),value.max(0),alpha=.13,color=color)
        ax.set_title(NAMES[method]);ax.set_xlabel('Optimization updates');ax.legend(fontsize=8)
    axes[0].set_ylabel('Recording-macro future RMSE (cm)');f.tight_layout();f.savefig(fig/'learning_curves.png');plt.close(f)
    f,ax=plt.subplots(figsize=(7,3.8));x=np.arange(len(folds));methods=['prefix_mlp','prefix_gru','prefix_ridge','prefix_knn']
    for k,method in enumerate(methods):
        values=[summary['folds'][fold]['methods'][method]['0.5']['recording_macro_future_rmse_m']*100 for fold in folds]
        ax.bar(x+(k-1.5)*.19,values,width=.18,color=COLORS[method],label=NAMES[method])
    ax.set_xticks(x,[f.upper() for f in folds]);ax.set_xlabel('Held-out lab (different validation/training splits)');ax.set_ylabel('Future RMSE (cm)');ax.set_ylim(top=6.3);ax.legend(fontsize=8,ncol=2);f.tight_layout();f.savefig(fig/'cross_lab_comparison.png');plt.close(f)
    # Deterministic illustrative cases: first segment of first three test recordings.
    a=np.load(out/'causal_dataset.npz');chosen=json.loads((out/'deployment.json').read_text())['family_selected_by_validation'];pred=np.load(out/'wang'/f'{chosen}_seed0_predictions.npz');indices=pred['segment_indices'];test_ep=a['episode'][indices]
    select=[int(np.flatnonzero(test_ep==eid)[0]) for eid in sorted(set(test_ep))[:3]];examples=[];f,axes=plt.subplots(1,3,figsize=(10,3.2))
    for ax,j in zip(axes,select):
        i=int(indices[j]);target=a['curves'][i]*a['distance'][i]*100;forecast=pred['predictions'][j,3]*a['distance'][i]*100;observed=a['sequence'][i,3,:,:3]*a['distance'][i]*100
        ax.plot(target[:,0],target[:,2],color='#777777',label='Target');ax.plot(observed[:,0],observed[:,2],'o-',ms=2,color='#172f4c',label='Observed prefix');ax.plot(forecast[51:,0],forecast[51:,2],color='#167d9a',label='Predicted future');ax.set_xlabel('Goal-axis position (cm)');ax.set_title(f'Segment {i}');examples.append({'segment_index':i,'episode':str(a['episode'][i]),'selection':'first segment of each of first three sorted test recordings','target_canonical_m':(target/100).tolist(),'observed_canonical_m':(observed/100).tolist(),'predicted_future_canonical_m':(forecast[51:]/100).tolist()})
    axes[0].set_ylabel('Vertical displacement (cm)');axes[0].legend(fontsize=7);f.tight_layout();f.savefig(fig/'trajectory_examples.png');plt.close(f);(out/'trajectory_examples.json').write_text(json.dumps(examples,indent=2))
    print(json.dumps({'primary':summary['folds']['wang']['methods'],'comparisons':summary['folds']['wang']['paired_comparisons']},indent=2));return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);analyze(p.parse_args().root)
