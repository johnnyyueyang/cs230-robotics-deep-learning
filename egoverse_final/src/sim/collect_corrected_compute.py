"""Summarize measured corrected-study collection and simulation time without double counting."""
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[2]


def main():
    base=ROOT/'results/sim/corrected_test';cohorts=[]
    for path in sorted(base.rglob('orchestration_*.json')):
        record=json.loads(path.read_text());assert record['status']=='complete'
        count=sum(len(list((path.parent/m).glob('trial_*_result.json'))) for m in record['methods'])
        cohorts.append({'file':path.relative_to(ROOT).as_posix(),'num_rollouts':count,**record})
    retained=sum(c['num_rollouts'] for c in cohorts)
    assert retained in (360,480)
    samples=[]
    for path in base.rglob('trial_*_result.json'):
        if any(part.startswith('_shards_') for part in path.parts):continue
        value=json.loads(path.read_text());match=re.match(r'(\d+)\s*MiB',value['gpu_memory_and_utilization_observed'])
        if match:samples.append(int(match.group(1)))
    starts=[datetime.fromisoformat(c['started_at_local']) for c in cohorts];ends=[datetime.fromisoformat(c['finished_at_local']) for c in cohorts]
    command="@(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match 'run_dynamic_corrected\\.py|collect_corrected\\.py|run_experiment_corrected\\.py|run_corrected_vision_cohorts\\.py' } | Select-Object ProcessId,Name,CommandLine) | ConvertTo-Json -Compress"
    p=subprocess.run(['powershell','-NoProfile','-Command',command],capture_output=True,text=True,check=True)
    processes=json.loads(p.stdout) if p.stdout.strip() else []
    if isinstance(processes,dict):processes=[processes]
    gpu=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True).stdout.strip()
    demos=[]
    for path in (ROOT/'results/sim/corrected_video').glob('*/worker_*_summary.json'):
        demos.append({'file':path.relative_to(ROOT).as_posix(),'summary':json.loads(path.read_text())})
    data=json.loads((ROOT/'data/vision_corrected/collection.json').read_text())
    result={'collected_at_local':datetime.now().astimezone().isoformat(),'cohorts':cohorts,'retained_rollouts':retained,'independent_scenes':60,'corrected_dataset_collection_seconds_including_startup':data['seconds_including_startup'],'corrected_dataset_frames':data['train']+data['validation'],'observed_first_physics_launch_to_last_finish_seconds':(max(ends)-min(starts)).total_seconds(),'observed_span_start':min(starts).isoformat(),'observed_span_finish':max(ends).isoformat(),'cumulative_simulator_worker_wall_seconds':sum(w['wall_seconds'] for c in cohorts for w in c['worker_results']),'timing_scope':'Collection, model training and simulations overlap. Worker occupancy is not elapsed time. First-to-last retained physics interval includes waiting for collection/model fitting. Training timings are separately recorded by the learning study. Video repeats excluded from benchmark.','selected_video_repeats':demos,'observed_device_memory_max_MiB':max(samples),'observed_device_memory_sample_count':len(samples),'memory_scope':'Maximum of per-trial nvidia-smi device-wide samples, including other processes; not a continuously measured allocation peak.','final_nvidia_smi_fields':['name','driver_version','total_MiB','used_MiB','utilization_percent'],'final_nvidia_smi_csv':gpu,'owned_simulation_processes':processes,'all_owned_simulation_processes_closed':not processes,'physics':'CPU PhysX at240Hz; GPU dynamics false in every result','rendering':'Isaac4.5 RTX throughD3D12 on local RTX4060Laptop8GB','cloud_cost_usd':0,'cloud_resources_provisioned':False}
    (base/'compute_provenance.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k] for k in ['retained_rollouts','observed_first_physics_launch_to_last_finish_seconds','cumulative_simulator_worker_wall_seconds','all_owned_simulation_processes_closed']},indent=2))


if __name__=='__main__':main()
