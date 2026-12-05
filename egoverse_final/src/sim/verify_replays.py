"""Audit physical video repeats and a separate live-camera inference demonstration."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import imageio.v2 as imageio

ROOT=Path(__file__).resolve().parents[2]

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--live',action='store_true')
    args=parser.parse_args();results=[]
    for file in sorted(args.folder.glob('*/trial_*_result.json')):
        result=json.loads(file.read_text());method=result['method'];trial=result['trial_id'];name=f'trial_{trial:03d}'
        reference=ROOT/'results/sim/test'/method
        old=json.loads((reference/f'{name}_result.json').read_text())
        rows=list(csv.DictReader((file.parent/f'{name}_states.csv').open()))
        baseline=list(csv.DictReader((reference/f'{name}_states.csv').open()))
        cols=[key for key in rows[0] if key!='phase']
        x=np.array([[float(r[key]) for key in cols] for r in rows]);y=np.array([[float(r[key]) for key in cols] for r in baseline])
        prefix=np.array([float(r['time_s'])<=5.8 for r in rows])
        transport=np.load(file.parent/f'{name}_transport.npz');old_transport=np.load(reference/f'{name}_transport.npz')
        final=np.array(result['final_cube_xyz']);goal=np.array(result['goal_xyz'])
        success=bool(result['max_cube_height_m']>.075 and abs(final[0]-goal[0])<.065 and abs(final[1]-goal[1])<.065 and .022<final[2]<.065 and result['final_speed_m_s']<.08)
        reader=imageio.get_reader(str(file.parent/f'{name}.mp4'));count=reader.count_frames();fps=reader.get_meta_data()['fps'];reader.close()
        checks={'all_pre_event_trace_rows_exact':np.array_equal(x[prefix],y[prefix]),
            'all481_causal_positions_exact':np.array_equal(transport['observed_xyz'],old_transport['observed_xyz']),
            'causal_phases_exact':np.array_equal(transport['observed_phase'],old_transport['observed_phase']),
            'scene_input_hash_same':result['input_sha256']==old['input_sha256'],
            'actual_goal_same':result['goal_xyz']==old['goal_xyz'],
            'zero_physics_time_during_render':result['measured_render_delta_max_s']==0,
            'success_recomputed':success==result['success'],
            'correct_video_frames':count==250 and fps==24}
        details={}
        if args.live:
            live=result['perturbation']['live_vision'];prediction=live['prediction']
            checks.update(helper_image_hash_matches=prediction['image_sha256']==sha(file.parent/f'{name}_live_observation.png'),
                helper_weight_hash_matches=prediction['checkpoint_sha256']==result['live_vision_checkpoint_sha256'],
                actual_live_prediction_drives_goal=np.array_equal(prediction['predicted_goal_xy'],result['perturbation']['perceived_goal_xyz'][:2]),
                no_cached_prediction_loaded=result['vision_predictions_sha256'] is None,
                zero_physics_time_during_inference=live['physics_time_advance_during_inference_s']==0,
                live_demo_excluded_from_benchmark=result['counted_in_benchmark'] is False,
                source_hash_matches=result['simulator_sha256']==sha(ROOT/'src/sim/run_live_demo.py'))
            details={'cold_inference_wall_seconds':live['cold_subprocess_wall_seconds'],
                'helper_elapsed_seconds_after_import':prediction['elapsed_seconds_after_import'],
                'live_vs_cached_prediction_l2_m':float(np.linalg.norm(np.array(prediction['predicted_goal_xy'])-old['perturbation']['perceived_goal_xyz'][:2])),
                'post_event_exact_trace':bool(np.array_equal(x,y)),
                'tolerance_policy':'Pre-event physics must match exactly. Post-event differences are reported without an acceptance cutoff because live renders and cached renders can differ; no model or target is tuned to force agreement.'}
        else:
            checks.update(all250_physical_trace_rows_exact=np.array_equal(x,y),
                source_hash_matches=result['simulator_sha256']==sha(ROOT/'src/sim/run_dynamic_final.py'))
        xyz_idx=[cols.index('cube_'+c) for c in 'xyz'];tcp_idx=[cols.index('tcp_'+c) for c in 'xyz']
        results.append({'method':method,'trial_id':trial,'checks':checks,'success':success,'benchmark_success':old['success'],
            'destination_error_m':result['destination_error_m'],
            'maximum_cube_trace_difference_m':float(np.linalg.norm(x[:,xyz_idx]-y[:,xyz_idx],axis=1).max()),
            'maximum_tcp_trace_difference_m':float(np.linalg.norm(x[:,tcp_idx]-y[:,tcp_idx],axis=1).max()),
            'video_sha256':sha(file.parent/f'{name}.mp4'),'video_frames':count,**details})
    assert results,'No replay results found'
    report={'passed':all(all(r['checks'].values()) for r in results),'live_inference':args.live,'results':results,
        'scope':'Selected repeats, not additional benchmark observations. Live processing pauses physics; no real-time claim.'}
    (args.folder/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()
