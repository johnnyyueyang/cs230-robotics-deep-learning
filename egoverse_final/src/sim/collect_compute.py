"""Collect measured simulation timing and local-resource provenance without rerunning physics."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def relative(path):
    return path.relative_to(ROOT).as_posix()


def powershell_json(script):
    result = subprocess.run(['powershell', '-NoProfile', '-Command', script], capture_output=True, text=True, check=True)
    return json.loads(result.stdout) if result.stdout.strip() else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-running', action='store_true')
    args = parser.parse_args()
    sim = ROOT / 'results/sim'
    cohorts = []
    for name in ('test', 'appearance_standard', 'appearance_augmented'):
        for path in sorted((sim / name).glob('orchestration_*.json')):
            record = read(path)
            if record['status'] != 'complete' and not args.allow_running:
                raise RuntimeError(f'Incomplete cohort: {path}')
            count = sum(len(list((path.parent / method).glob('trial_*_result.json'))) for method in record['methods'])
            cohorts.append({'folder': relative(path.parent), 'source': relative(path), 'num_rollouts': count, **record})
    complete = [c for c in cohorts if c['status'] == 'complete']
    starts = [datetime.fromisoformat(c['started_at_local']) for c in complete]
    ends = [datetime.fromisoformat(c['finished_at_local']) for c in complete]
    worker_sum = sum(w['wall_seconds'] for c in complete for w in c['worker_results'])
    demos = []
    for folder in ('live_demo', 'video_replays'):
        summaries = list((sim / folder).glob('worker_*_summary.json'))
        for path in summaries:
            demos.append({'folder': relative(path.parent), 'source': relative(path), 'summary': read(path),
                          'verification': read(path.parent / 'verification.json')})
    development = []
    for folder in ('development', 'development_pilot'):
        summaries = list((sim / folder).glob('worker*summary.json'))
        development.append({'folder': folder, 'summaries': [read(p) for p in summaries],
                            'orchestration': [read(p) for p in (sim / folder).glob('orchestration*.json')]})
    hardware = powershell_json("$os=Get-CimInstance Win32_OperatingSystem; $cpu=Get-CimInstance Win32_Processor; [pscustomobject]@{os=$os.Caption;ram_total_kib=$os.TotalVisibleMemorySize;ram_free_kib=$os.FreePhysicalMemory;cpu=$cpu.Name;cpu_cores=$cpu.NumberOfCores;cpu_logical_processors=$cpu.NumberOfLogicalProcessors;drives=@(Get-PSDrive -PSProvider FileSystem | Where-Object {$_.Name -in @('C','D')} | Select-Object Name,Free,Used)} | ConvertTo-Json -Depth 5 -Compress")
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True).stdout.strip()
    processes = powershell_json("@(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match 'run_dynamic_final.py|run_live_demo.py|run_dynamic.py|run_experiment.py' } | Select-Object ProcessId,Name,CommandLine) | ConvertTo-Json -Compress")
    if isinstance(processes, dict):
        processes = [processes]
    hashes = {}
    for filename in ('src/sim/run_dynamic_final.py', 'src/sim/controllers_final.py', 'src/sim/run_live_demo.py', 'src/learning/predict.py', 'results/sim/inputs/test.npz', 'results/sim/inputs/development.npz'):
        hashes[filename] = hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()
    result = {
        'collected_at_local': datetime.now().astimezone().isoformat(),
        'scope': 'Final-project simulation only. Learning, calibration rendering, document preparation and milestone experiments are excluded from these timings.',
        'cohorts': cohorts,
        'retained_benchmark_rollouts': sum(c['num_rollouts'] for c in cohorts),
        'retained_benchmark_scenes': 60,
        'observed_span_first_retained_start_to_last_finish_seconds': (max(ends) - min(starts)).total_seconds(),
        'observed_span_start': min(starts).isoformat(),
        'observed_span_finish': max(ends).isoformat(),
        'sum_worker_process_wall_seconds': worker_sum,
        'timing_interpretation': 'Cohorts overlap. The interval from first retained start to last retained finish includes scheduling gaps and intervening work. The sum of worker process wall seconds is cumulative process occupancy, NOT elapsed time or GPU kernel time. Internal application summaries omit some process startup/shutdown overhead; orchestration wall times include it.',
        'development_experiments': development,
        'selected_supplemental_repeats_excluded_from_benchmark': demos,
        'excluded_attempts': [
            {'folder': 'results/sim/development_capture_stale_interrupted', 'reason': 'Interrupted development capture used insufficient renderer flush; excluded from retained images and metrics.'},
            {'folder': 'results/sim/interrupted_test_orchestration_not_analyzed', 'reason': 'Interrupted orchestration during addition of prespecified vision-prefix arm; complete fixed scene list rerun from a clean output directory with frozen source. Archived attempts excluded from metrics and model/controller selection.'},
            {'file': 'results/sim/initial_missing_cache.log', 'reason': 'Initial extension-cache startup attempt, no retained physics results.'}
        ],
        'hardware_at_collection': hardware,
        'nvidia_smi_csv_fields': ['name', 'driver_version', 'memory_total_MiB', 'memory_used_MiB', 'utilization_percent'],
        'nvidia_smi_csv_at_collection': gpu,
        'documented_concurrent_device_memory_sample_MiB': 4445,
        'memory_sample_note': 'One nvidia-smi sample during two concurrent Isaac processes; device-wide usage includes display/other consumers. No continuous peak-memory instrument was installed, so this is not a measured peak.',
        'backend': {'version': 'Isaac Sim 4.5', 'physics': 'CPU PhysX; GPU dynamics explicitly false in every retained result', 'rendering': 'RTX rendering through D3D12 on RTX 4060 Laptop GPU', 'training': 'CUDA training handled separately; no CPU-vs-GPU training timing comparison is inferred'},
        'environment': {'isaac_python': 'D:/CodexEgoVerseWork/i/python.exe', 'isaac_python_version': '3.10.22', 'interpreter_target': 'workspace work/isaac310', 'extension_cache': 'D:/CodexEgoVerseWork/isaac45_downloaded_extensions', 'temporary_directory': 'D:/CodexEgoVerseWork/temp', 'cache_note': 'Task-owned D cache reused through verified Windows directory junctions. Missing C cache child junctions were restored without overwriting existing C contents. No driver, registry, or system GPU changes.', 'launch_flags': ['--/app/vulkan=false', '--/renderer/multiGpu/enabled=false', '--/renderer/activeGpu=0']},
        'cloud': {'attempted': False, 'cost_usd': 0, 'reason': 'Scoped training and all retained physics experiments completed locally; no cloud instances provisioned.'},
        'owned_simulation_processes_at_collection': processes,
        'all_owned_simulation_processes_closed': not processes,
        'source_and_input_sha256': hashes,
    }
    target = sim / 'compute_provenance.json'
    target.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('retained_benchmark_rollouts', 'observed_span_first_retained_start_to_last_finish_seconds', 'sum_worker_process_wall_seconds', 'all_owned_simulation_processes_closed')}, indent=2))


if __name__ == '__main__':
    main()
