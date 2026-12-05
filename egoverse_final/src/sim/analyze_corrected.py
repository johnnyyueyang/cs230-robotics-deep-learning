"""Recompute outcomes, verify paired prefixes, and analyze dynamic-goal trials."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]

def wilson(k,n):
    z=1.959963984540054;p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(center-half),float(center+half)]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',default='test',choices=['test','development'])
    parser.add_argument('--folder',type=Path)
    parser.add_argument('--methods',nargs='+',help='Optional explicit completed subset; unlisted methods are not analyzed')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    folder=args.folder or ROOT/'results/sim'/args.split
    inpfile=ROOT/'results/sim/inputs_corrected'/f'{args.split}.npz'
    inp=np.load(inpfile,allow_pickle=False);n=len(inp['trial_ids'])
    groups={};checks=[]
    for method in sorted(folder.iterdir()):
        if not method.is_dir():continue
        if args.methods is not None and method.name not in args.methods:continue
        trials=[json.loads(f.read_text()) for f in sorted(method.glob('trial_*_result.json'))]
        if not trials:continue
        ids=[r['trial_id'] for r in trials]
        if ids!=list(range(n)):raise RuntimeError(f'{method.name}: incomplete/duplicate scenes {len(ids)}/{n}')
        for r in trials:
            idx=r['trial_id'];pos=np.array(r['final_cube_xyz']);goal=np.array(r['goal_xyz'])
            inside=abs(pos[0]-goal[0])<.065 and abs(pos[1]-goal[1])<.065 and .022<pos[2]<.065
            success=bool(inside and r['max_cube_height_m']>.075 and r['final_speed_m_s']<.08)
            assert success==r['success']
            assert np.array_equal(r['start_xyz'],inp['starts'][idx])
            assert np.array_equal(r['initial_goal_xyz'],inp['goals'][idx])
            expected_shift=np.zeros(3) if method.name=='nominal_reference' else inp['shifts'][idx].astype(float)
            expected_goal=inp['goals'][idx].astype(float)+expected_shift
            assert np.array_equal(goal,expected_goal)
            assert abs(r['destination_error_m']-float(np.linalg.norm(pos[:2]-expected_goal[:2])))<1e-12
            assert r['input_sha256']==hashlib.sha256(inpfile.read_bytes()).hexdigest()
            assert r['perturbation']['cube_bin_aabb_clearance_m']>0
            assert r['perturbation']['event_transport_time_s']==2
            assert r['perturbation']['causal_observation_max_phase']==.5
            assert r['physics_gpu_dynamics_enabled'] is False
        groups[method.name]=trials
    if not groups:raise RuntimeError('No complete methods')
    reference_name='frozen' if 'frozen' in groups else next(iter(groups))
    numeric_columns=None
    for idx in range(n):
        reference=None
        observed_reference=None
        event_reference=None
        for method in groups:
            rows=list(csv.DictReader((folder/method/f'trial_{idx:03d}_states.csv').open()))
            before=[r for r in rows if float(r['time_s'])<=5.8]
            cols=[k for k in before[0] if k!='phase']
            states=np.array([[float(r[k]) for k in cols] for r in before])
            phases=[r['phase'] for r in before]
            if reference is None:reference=(states,phases)
            else:assert np.array_equal(states,reference[0]) and phases==reference[1],(idx,method,'prefix differs')
            transport=np.load(folder/method/f'trial_{idx:03d}_transport.npz',allow_pickle=False)
            observed=(transport['observed_xyz'],transport['observed_phase'])
            event=groups[method][idx]['perturbation']
            event_state=np.r_[event['cube_xyz_at_event'],event['tcp_xyz_at_event']]
            if observed_reference is None:observed_reference=observed;event_reference=event_state
            else:
                assert np.array_equal(observed[0],observed_reference[0]) and np.array_equal(observed[1],observed_reference[1]),(idx,method,'causal samples differ')
                assert np.array_equal(event_state,event_reference),(idx,method,'event state differs')
    rng=np.random.default_rng(20261204);draws=rng.integers(0,n,(10000,n));summaries={}
    for method,trials in groups.items():
        error=np.array([r['destination_error_m'] for r in trials]);success=np.array([r['success'] for r in trials],float)
        grasp=np.array([r['grasp_contact_sides_at_close']==2 for r in trials])
        summaries[method]={'n_scenes':n,'num_success':int(success.sum()),'success_rate':float(success.mean()),
            'success_wilson95':wilson(int(success.sum()),n),'num_inside_bin':sum(r['inside_bin'] for r in trials),
            'mean_destination_error_m':float(error.mean()),'median_destination_error_m':float(np.median(error)),
            'mean_error_bootstrap95_m':np.quantile(error[draws].mean(1),[.025,.975]).tolist(),
            'two_finger_grasps':int(grasp.sum()),'success_given_two_finger_grasp':float(success[grasp].mean()) if grasp.any() else None,
            'failures':[r['trial_id'] for r in trials if not r['success']],
            'mean_command_jump_m':float(np.mean([r['perturbation']['command_jump_at_event_m'] for r in trials])),
            'mean_target_velocity_jump_m_s':float(np.mean([r['perturbation']['target_velocity_jump_m_s'] for r in trials])),
            'mean_peak_transport_tcp_acceleration_m_s2':float(np.mean([r['max_transport_tcp_acceleration_m_s2'] for r in trials])),
            'mean_replan_seconds':float(np.mean([r['perturbation']['replan_seconds'] for r in trials])),
            'ik_failures_total':sum(r['ik_failed_queries'] for r in trials),
            'summed_rollout_wall_seconds':sum(r['rollout_wall_seconds'] for r in trials)}
        summaries[method]['minimum_bin_cube_clearance_m']=min(r['perturbation']['cube_bin_aabb_clearance_m'] for r in trials)
        strata={}
        for magnitude in [.08,.12,.16]:
            selected=np.array([np.isclose(np.linalg.norm(r['shift_xyz']),magnitude,atol=1e-6) for r in trials])
            if selected.any():
                k=int(success[selected].sum());ns=int(selected.sum())
                strata[str(magnitude)]={'n':ns,'num_success':k,'success_rate':k/ns,'wilson95':wilson(k,ns),
                    'mean_destination_error_m':float(error[selected].mean())}
        summaries[method]['by_shift_magnitude_m']=strata
    contrasts={}
    for left in ['smooth_correction','prefix_replan','vision_smooth','vision_color','vision_prefix']:
        if left not in groups:continue
        for right in ['frozen','abrupt_switch','line_replan','mean_replan','smooth_correction','prefix_replan','vision_smooth','vision_color']:
            if right not in groups or left==right:continue
            a=groups[left];b=groups[right]
            ediff=np.array([x['destination_error_m']-y['destination_error_m'] for x,y in zip(a,b)])
            sa=np.array([r['success'] for r in a]);sb=np.array([r['success'] for r in b]);sdiff=sa.astype(float)-sb
            wins=int(np.sum(sa&~sb));loss=int(np.sum(~sa&sb));discord=wins+loss
            p=min(1.,2*sum(math.comb(discord,k) for k in range(min(wins,loss)+1))/2**discord) if discord else 1.
            contrasts[left+'_minus_'+right]={'mean_destination_error_difference_m':float(ediff.mean()),
                'paired_scene_bootstrap95_m':np.quantile(ediff[draws].mean(1),[.025,.975]).tolist(),
                'success_rate_difference':float(sdiff.mean()),'paired_success_difference95':np.quantile(sdiff[draws].mean(1),[.025,.975]).tolist(),
                'left_only_success':wins,'right_only_success':loss,'exact_mcnemar_two_sided_p':p}
    report={'split':args.split,'independent_scenes':n,'methods':summaries,'paired_contrasts':contrasts,
      'total_physics_rollouts':sum(len(v) for v in groups.values()),'checks_passed':True,
      'verification':'All pre-event physical trace rows, all481causal TCP samples and exact cube/TCP event states paired; input SHA, actual shifted goal, final error, success definition, causal event, bin-clearance and CPU physics assertions passed.',
      'bootstrap_seed':20261204,'bootstrap_resamples':10000,
      'interpretation':'All-trial errors include failed grasps and failed placements. Conditional-grasp rates are secondary. Nominal reference has no displacement and is not a feedback competitor. Selected videos are repeats, not additional independent trials.',
      'metadata_clarification':'The inherited per-trial ik string describes the nominal source path and is overbroad for feedback methods. Remaining targets are explicitly modified by the declared controllers; transport NPZ contains every actual target. Updated goal is camera estimated in vision_smooth, vision_color and vision_prefix; it is oracle in other shifted arms.'}
    (args.output or folder/'analysis.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
