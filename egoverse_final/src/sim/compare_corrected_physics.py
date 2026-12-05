"""Audit all fresh correction-study cohorts and estimate paired scene contrasts."""
import csv
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from analyze_dynamic import wilson

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/sim/corrected_test'
FOLDERS={'frozen':BASE/'oracle/frozen','oracle_smooth':BASE/'oracle/smooth_correction',
    **{name:BASE/name/'vision_smooth' for name in ['static_mild_clean','corrected4800_mild_clean','static_broad_clean','corrected4800_broad_clean','static_broad_hue','corrected4800_broad_hue']}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clean-only',action='store_true',help='Apply the documented external deadline amendment, excluding unexecuted hue-physics cohorts')
    args=parser.parse_args()
    folders={k:v for k,v in FOLDERS.items() if not args.clean_only or not k.endswith('_hue')}
    input_path=ROOT/'results/sim/inputs_corrected/test.npz';inp=np.load(input_path,allow_pickle=False)
    sha=hashlib.sha256(input_path.read_bytes()).hexdigest();n=len(inp['trial_ids']);assert n==60
    simulator_sha=hashlib.sha256((ROOT/'src/sim/run_dynamic_corrected.py').read_bytes()).hexdigest()
    controller_sha=hashlib.sha256((ROOT/'src/sim/controllers_final.py').read_bytes()).hexdigest()
    groups={};ref_observations={};ref_events={};ref_states={};ref_targets={}
    prediction_files={hashlib.sha256(p.read_bytes()).hexdigest():p
        for name in ('vision_corrected','vision_corrected_extended')
        for p in (ROOT/'results'/name).rglob('*.npz')}
    for name,folder in folders.items():
        rows=[json.loads(p.read_text()) for p in sorted(folder.glob('trial_*_result.json'))]
        assert [r['trial_id'] for r in rows]==list(range(n)),(name,'incomplete')
        for i,r in enumerate(rows):
            actual=inp['goals'][i].astype(float)+inp['shifts'][i].astype(float)
            assert np.array_equal(actual,r['goal_xyz']) and np.array_equal(r['start_xyz'],inp['starts'][i])
            assert r['scene_seed']==2026120412 and r['input_sha256']==sha
            assert r['simulator_sha256']==simulator_sha and r['controller_source_sha256']==controller_sha
            assert r['physics_gpu_dynamics_enabled'] is False
            assert r['measured_render_delta_max_s']==0. if r['render_calls'] else r['measured_render_delta_max_s'] is None
            final=np.array(r['final_cube_xyz']);err=float(np.linalg.norm(final[:2]-actual[:2]))
            success=bool(r['max_cube_height_m']>.075 and np.all(np.abs(final[:2]-actual[:2])<.065) and .022<final[2]<.065 and r['final_speed_m_s']<.08)
            assert abs(err-r['destination_error_m'])<1e-12 and success==r['success']
            event=r['perturbation'];assert event['cube_bin_aabb_clearance_m']>0 and event['causal_observation_count']==481 and event['causal_observation_max_phase']==.5
            if r['vision_predictions_sha256'] is not None:
                prediction_path=prediction_files[r['vision_predictions_sha256']]
                prediction=np.load(prediction_path,allow_pickle=False)
                matches=np.flatnonzero(prediction['trial_ids']==i);assert len(matches)==1
                assert np.array_equal(event['perceived_goal_xyz'][:2],prediction['predicted_goal_xy'][matches[0]])
            packed=np.load(folder/f'trial_{i:03d}_transport.npz',allow_pickle=False)
            observations=np.c_[packed['observed_xyz'],packed['observed_phase']]
            targets=packed['targets'][:480] if 'targets' in packed.files else packed['command_xyz'][:480]
            event_state=np.r_[event['cube_xyz_at_event'],event['tcp_xyz_at_event']]
            trace=[t for t in csv.DictReader((folder/f'trial_{i:03d}_states.csv').open()) if float(t['time_s'])<=5.8]
            states=np.array([[float(v) for k,v in t.items() if k!='phase'] for t in trace])
            if i not in ref_observations:
                ref_observations[i]=observations;ref_events[i]=event_state;ref_states[i]=states;ref_targets[i]=targets
            else:
                assert np.array_equal(observations,ref_observations[i]),(name,i,'causal prefix')
                assert np.array_equal(event_state,ref_events[i]),(name,i,'event state')
                assert np.array_equal(states,ref_states[i]),(name,i,'physical prefix')
                assert np.array_equal(targets,ref_targets[i]),(name,i,'command prefix')
        groups[name]=rows
    rng=np.random.default_rng(2026120413);draws=rng.integers(0,n,(10000,n));summaries={}
    for name,rows in groups.items():
        success=np.array([r['success'] for r in rows]);error=np.array([r['destination_error_m'] for r in rows]);lift=np.array([r['max_cube_height_m']>.075 for r in rows])
        summaries[name]={'n':n,'num_success':int(success.sum()),'success_rate':float(success.mean()),'success_wilson95':wilson(int(success.sum()),n),'mean_error_m':float(error.mean()),'median_error_m':float(np.median(error)),'mean_error_bootstrap95_m':np.quantile(error[draws].mean(1),[.025,.975]).tolist(),'failure_ids':np.flatnonzero(~success).tolist(),'never_lifted_ids':np.flatnonzero(~lift).tolist(),'lifted_but_failed_ids':np.flatnonzero(lift&~success).tolist(),'ik_failed_queries':sum(r['ik_failed_queries'] for r in rows),'mean_command_increment_m':float(np.mean([r['perturbation']['command_jump_at_event_m'] for r in rows])),'sum_rollout_wall_seconds':sum(r['rollout_wall_seconds'] for r in rows),'prediction_sha256':sorted(set(r['vision_predictions_sha256'] for r in rows),key=str)}
    contrasts={}
    pairs=[('oracle_smooth','frozen'),('corrected4800_mild_clean','static_mild_clean'),('corrected4800_broad_clean','static_broad_clean'),('corrected4800_broad_hue','static_broad_hue'),('corrected4800_broad_clean','corrected4800_mild_clean'),('corrected4800_broad_hue','corrected4800_broad_clean')]
    for left,right in pairs:
        if left not in groups or right not in groups:continue
        a=groups[left];b=groups[right];ediff=np.array([x['destination_error_m']-y['destination_error_m'] for x,y in zip(a,b)])
        sa=np.array([r['success'] for r in a]);sb=np.array([r['success'] for r in b]);sdiff=sa.astype(float)-sb
        wins=int(np.sum(sa&~sb));losses=int(np.sum(~sa&sb));discord=wins+losses
        p=min(1.,2*sum(math.comb(discord,k) for k in range(min(wins,losses)+1))/2**discord) if discord else 1.
        contrasts[left+'_minus_'+right]={'mean_error_difference_m':float(ediff.mean()),'paired_error_bootstrap95_m':np.quantile(ediff[draws].mean(1),[.025,.975]).tolist(),'success_difference':float(sdiff.mean()),'paired_success_bootstrap95':np.quantile(sdiff[draws].mean(1),[.025,.975]).tolist(),'left_only_success':wins,'right_only_success':losses,'mcnemar_exact_two_sided_p':p}
    result={'passed':True,'fresh_scene_seed':2026120412,'independent_scene_count':60,'retained_rollouts':60*len(groups),'input_sha256':sha,'methods':summaries,'contrasts':contrasts,'bootstrap_seed':2026120413,'bootstrap_resamples':10000,'prefix_audit':'All physical CSV pre-event rows, all481measured causal samples, event cube/TCP states and pre-event commanded targets exactly equal across every executed condition for each scene.','outcome_audit':'Success and all-trial destination error recomputed from physical final state and true shifted bin. Failures retained; no model or controller tuning used test data.','scope':'Same learned source transport, same smooth feedback except frozen control, same real contact simulator. Selected video repeats are excluded.','deadline_amendment_applied':args.clean_only,'unexecuted_if_amended':['static_broad_hue','corrected4800_broad_hue'] if args.clean_only else []}
    (BASE/'analysis.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v['num_success'] for k,v in summaries.items()},indent=2))


if __name__=='__main__':main()
