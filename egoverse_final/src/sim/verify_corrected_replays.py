"""Verify corrected-study video repeats against their corresponding frozen trials."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import imageio.v2 as imageio

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--reference-group',required=True)
    args=p.parse_args();results=[]
    for file in sorted(args.folder.glob('*/trial_*_result.json')):
        result=json.loads(file.read_text());trial=result['trial_id'];name=f'trial_{trial:03d}'
        ref=ROOT/'results/sim/corrected_test'/args.reference_group/result['method']
        old=json.loads((ref/f'{name}_result.json').read_text())
        rows=list(csv.DictReader((file.parent/f'{name}_states.csv').open()))
        baseline=list(csv.DictReader((ref/f'{name}_states.csv').open()))
        columns=[k for k in rows[0] if k!='phase']
        actual=np.array([[float(r[k]) for k in columns] for r in rows]);expected=np.array([[float(r[k]) for k in columns] for r in baseline])
        transport=np.load(file.parent/f'{name}_transport.npz');old_transport=np.load(ref/f'{name}_transport.npz')
        reader=imageio.get_reader(str(file.parent/f'{name}.mp4'));count=reader.count_frames();fps=reader.get_meta_data()['fps'];reader.close()
        checks={'all250_physical_trace_rows_exact':np.array_equal(actual,expected),'all481_measured_prefix_samples_exact':np.array_equal(transport['observed_xyz'],old_transport['observed_xyz']),'all960_transport_targets_exact':np.array_equal(transport['targets'],old_transport['targets']),'input_hash_same':result['input_sha256']==old['input_sha256'],'predictions_hash_same':result['vision_predictions_sha256']==old['vision_predictions_sha256'],'outcome_same':result['success']==old['success'] and result['destination_error_m']==old['destination_error_m'],'render_advances_zero_physics_time':result['measured_render_delta_max_s']==0.,'video_250frames_at24fps':count==250 and fps==24,'frozen_source_hash_matches':result['simulator_sha256']==hashlib.sha256((ROOT/'src/sim/run_dynamic_corrected.py').read_bytes()).hexdigest()}
        results.append({'trial_id':trial,'method':result['method'],'reference_group':args.reference_group,'checks':checks,'success':result['success'],'destination_error_m':result['destination_error_m'],'video':str(file.parent/f'{name}.mp4'),'video_sha256':hashlib.sha256((file.parent/f'{name}.mp4').read_bytes()).hexdigest()})
    assert results
    report={'passed':all(all(r['checks'].values()) for r in results),'scope':'Selected offline benchmark replays with frozen image predictions; not live inference and not additional independent trials. Scene0 predesignated before results.','results':results}
    (args.folder/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    assert report['passed']


if __name__=='__main__':main()
