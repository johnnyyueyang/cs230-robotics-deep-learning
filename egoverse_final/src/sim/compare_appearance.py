"""Compare robot outcomes across two camera-training conditions on matched scenes."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest


def read_trials(folder):
    files = sorted(folder.glob('trial_*_result.json'))
    records = [json.loads(file.read_text()) for file in files]
    if [trial['trial_id'] for trial in records] != list(range(60)):
        raise ValueError(f'Expected the completed 60-scene test in {folder}')
    return records


def compare(standard_folder, augmented_folder):
    standard, augmented = map(read_trials, [standard_folder, augmented_folder])
    outcomes = []
    for first, second in zip(standard, augmented):
        for key in ('trial_id','input_sha256','simulator_sha256','start_xyz','goal_xyz','shift_xyz','initial_goal_xyz'):
            if first[key] != second[key]:
                raise ValueError(f'Scene {first["trial_id"]} differs in {key}')
        name = f'trial_{first["trial_id"]:03d}_states.csv'
        state_prefixes = []
        for folder in (standard_folder, augmented_folder):
            with (folder / name).open(newline='') as stream:
                prefix = [r for r in csv.DictReader(stream)
                          if float(r['time_s']) < first['perturbation']['event_global_time_s'] - 1e-7]
                state_prefixes.append(prefix)
        if not state_prefixes[0] or state_prefixes[0] != state_prefixes[1]:
            raise ValueError(f'Physical states differed before intervention for scene {first["trial_id"]}')
        values = []
        for trial in (first,second):
            xy = np.array(trial['final_cube_xyz'][:2])
            distance_mm = float(np.linalg.norm(xy - trial['goal_xyz'][:2]) * 1000.)
            if abs(distance_mm - 1000 * trial['destination_error_m']) > 1e-6:
                raise ValueError('Stored endpoint error disagrees with final pose')
            values.append([distance_mm, int(trial['success'])])
        outcomes.append(values)
    outcomes = np.array(outcomes)
    delta = outcomes[:,1] - outcomes[:,0]
    draw = np.random.default_rng(20261205).integers(0,60,size=(10000,60))
    low, high = np.quantile(delta[draw].mean(axis=1), [.025,.975], axis=0)
    gain = int(np.sum(delta[:,1] > 0))
    loss = int(np.sum(delta[:,1] < 0))
    exact_p = binomtest(gain, gain+loss,p=.5).pvalue if gain+loss else 1.0
    return {
        'condition':'Same prespecified novel-hue transform applied offline to all 60 post-shift camera images.',
        'methods':['standard_heatmap_seed0','broadly_augmented_heatmap_seed0'],
        'physics_controller':'vision_smooth, unchanged smooth adjustment of the original EgoVerse transfer path',
        'independent_paired_scenes':len(outcomes),
        'standard_mean_error_mm':float(outcomes[:,0,0].mean()),
        'augmented_mean_error_mm':float(outcomes[:,1,0].mean()),
        'standard_successes':int(outcomes[:,0,1].sum()),
        'augmented_successes':int(outcomes[:,1,1].sum()),
        'standard_ik_failed_queries':sum(r['ik_failed_queries'] for r in standard),
        'augmented_ik_failed_queries':sum(r['ik_failed_queries'] for r in augmented),
        'standard_scenes_with_ik_failure':sum(r['ik_failed_queries']>0 for r in standard),
        'augmented_scenes_with_ik_failure':sum(r['ik_failed_queries']>0 for r in augmented),
        'augmented_minus_standard_error_mm':float(delta[:,0].mean()),
        'paired_95_percent_interval_error_mm':[float(low[0]),float(high[0])],
        'augmented_minus_standard_success_rate':float(delta[:,1].mean()),
        'paired_95_percent_interval_success_rate':[float(low[1]),float(high[1])],
        'augmented_only_success':gain,'standard_only_success':loss,'paired_exact_mcnemar_p':float(exact_p),
        'paired_pre_event_traces_verified':True
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--standard',type=Path,required=True)
    parser.add_argument('--augmented',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    report = compare(args.standard,args.augmented)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
