"""Deadline-only scheduler: run one frozen60-scene condition in three20-scene apps."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def run(args):
    output=args.output.absolute();parent=output.parent
    if output.exists():raise FileExistsError(output)
    began=time.perf_counter();started=datetime.now().astimezone().isoformat()
    first=['corrected4800_broad_clean','static_broad_clean','static_mild_clean']
    # Do not exceed three active Isaac apps. All earlier cohorts must finish.
    while True:
        statuses=[]
        for name in first:
            files=list((parent/name).glob('orchestration_*.json'))
            statuses.append(bool(files) and json.loads(files[0].read_text()).get('status')=='complete')
        if all(statuses):break
        if time.perf_counter()-began>180:raise RuntimeError('Earlier cohorts did not finish within scheduler boundary')
        time.sleep(.5)
    output.mkdir(parents=True)
    shards=parent/'_shards_corrected4800_mild_clean'
    if shards.exists():raise FileExistsError(shards)
    shards.mkdir()
    report={'methods':['vision_smooth'],'workers':3,'started_at_local':started,'worker_results':[],'status':'running','scheduler':'Three disjoint20-scene apps, frozen simulator/controller unchanged. Waited for earlier cohorts to exit. Exactly60retained trials, no duplicates.'}
    reportfile=output/'orchestration_vision_smooth.json';reportfile.write_text(json.dumps(report,indent=2))
    python=args.python.absolute();env=os.environ.copy();env['TEMP']=env['TMP']=str(args.temp_dir.absolute())
    env['PATH']=os.pathsep.join([str(python.parent),str(python.parent/'Library/bin'),env.get('PATH','')])
    source=Path(__file__).with_name('run_dynamic_corrected.py')
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    def launch(index):
        ids=list(range(index*20,(index+1)*20));folder=shards/f'shard_{index}';folder.mkdir()
        cmd=[str(python),'-u',str(source),'--split','test','--methods','vision_smooth','--trials',*[str(i) for i in ids],'--vision-predictions',str(args.vision_predictions.absolute()),'--output',str(folder)]
        start=time.perf_counter()
        with (folder/'run.log').open('w',encoding='utf-8') as stream:child=subprocess.run(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT,check=False)
        return {'methods':['vision_smooth'],'trial_ids':ids,'exit_code':child.returncode,'wall_seconds':time.perf_counter()-start,'start_offset_seconds':start-began,'end_offset_seconds':time.perf_counter()-began,'folder':str(folder)}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(launch,i) for i in range(3)]
        for future in as_completed(futures):
            row=future.result();report['worker_results'].append(row);reportfile.write_text(json.dumps(report,indent=2))
    assert all(r['exit_code']==0 for r in report['worker_results']),report
    canonical=output/'vision_smooth';canonical.mkdir();seen=[]
    for index in range(3):
        folder=shards/f'shard_{index}'/'vision_smooth'
        files=sorted(folder.glob('trial_*_result.json'))
        assert [json.loads(f.read_text())['trial_id'] for f in files]==list(range(index*20,(index+1)*20))
        for file in folder.glob('trial_*'):
            target=canonical/file.name
            if target.exists():raise FileExistsError(target)
            shutil.copy2(file,target)
        seen.extend(json.loads(f.read_text()) for f in files)
    seen.sort(key=lambda r:r['trial_id']);assert [r['trial_id'] for r in seen]==list(range(60))
    assert all(r['simulator_sha256']==source_hash for r in seen)
    shutil.copy2(shards/'shard_0/calibration.json',output/'calibration.json')
    (output/'worker_vision_smooth_all_trials.json').write_text(json.dumps(seen,indent=2))
    summary={'backend':'Isaac Sim4.5 / CPU PhysX and D3D12 RTX rendering','scene_seed':2026120412,'num_rollouts':60,'parallel_shards':3,'wall_seconds_including_parallel_startups':time.perf_counter()-began,'methods':[{'method':'vision_smooth','num_trials':60,'num_success':sum(r['success'] for r in seen),'mean_destination_error_m':sum(r['destination_error_m'] for r in seen)/60,'rollout_wall_seconds':sum(r['rollout_wall_seconds'] for r in seen)}],'source_sha256':source_hash,'note':'Only scheduling changed. Pertrial files copied byte-for-byte from three disjoint source folders; paired physical-prefix verification is required before reporting.'}
    (output/'worker_vision_smooth_summary.json').write_text(json.dumps(summary,indent=2))
    report.update(status='complete',finished_at_local=datetime.now().astimezone().isoformat(),experiment_wall_seconds=time.perf_counter()-began,merged_unique_trial_count=60)
    reportfile.write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
