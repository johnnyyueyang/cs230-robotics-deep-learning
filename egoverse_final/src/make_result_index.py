"""Produce a human-readable quantitative index from the final verified outputs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results'


def load(relative):
    return json.loads((RESULTS/relative).read_text())


def make():
    motion=load('learning/analysis.json')
    standard=load('vision/heldout.json')
    chosen=load('vision/deployment_choice.json')
    robot=load('sim/test/analysis.json')
    shifted=load('sim/appearance/comparison.json')
    checks=load('learning/verification.json')
    assert checks['passed'] and robot['checks_passed'] and shifted['paired_pre_event_traces_verified']
    lines=[
        '# Measured results',
        '',
        'Human errors measure the distance between a forecast and the recorded hand. Robot errors measure the final horizontal distance from the cube center to the bin center. Lower values are better for each, and their scales describe different tasks.',
        '',
        '## Forecasting human motion',
        '',
        'The model sees the first half of each movement. All methods predict the same 49 future samples. Errors give each recording equal weight. Neural seeds are averaged within the recording before computing the root mean squared error in centimeters.',
        '',
        '| Held-out laboratory | Recordings | Straight path | Ridge on latest position | Feedforward network | Recurrent network |',
        '|---|---:|---:|---:|---:|---:|'
    ]
    for key in ['wang','song','eth','rl2']:
        methods=motion['folds'][key]['methods']
        names=['connected_line','last_point_ridge','prefix_mlp','prefix_gru']
        vals=[methods[n]['0.5']['recording_macro_future_rmse_m']*100 for n in names]
        count=methods[names[0]]['0.5']['recordings']
        lines.append(f'| {key.upper()} | {count} | '+' | '.join(f'{v:.2f}' for v in vals)+' |')
    methods=motion['folds']['wang']['methods']
    old=methods['milestone_endpoint_bc']['0.5']['recording_macro_future_rmse_m']*100
    lines += ['',f'The original endpoint model scored {old:.2f} cm on this same second-half horizon in the primary Wang split. See `results/learning/analysis.json` for recording-paired confidence intervals and all four observation fractions.','',
              '## Bin localization and physical placement','',
              f'The validation-selected neural estimator ({chosen["method"]}) had mean horizontal localization error {standard["methods"][chosen["method"]]["mean_mm"]:.2f} mm across the 60 post-move images. Color segmentation scored {standard["methods"]["color"]["mean_mm"]:.2f} mm. Keeping the previous goal scored {standard["methods"]["original_goal"]["mean_mm"]:.1f} mm.','',
              '| Robot condition | Successful scenes | Mean placement error (mm) | Median (mm) |',
              '|---|---:|---:|---:|']
    labels=[('nominal_reference','Stationary bin reference'),('frozen','Follow original path after move'),('abrupt_switch','Immediate shift'),('smooth_correction','Smooth shift, supplied goal'),
            ('line_replan','Straight continuation, supplied goal'),('mean_replan','Mean human path, supplied goal'),('prefix_replan','Learned continuation, supplied goal'),
            ('vision_smooth','Smooth shift, camera goal'),('vision_color','Smooth shift, color segmentation'),('vision_prefix','Learned continuation, camera goal')]
    for key,label in labels:
        r=robot['methods'][key]
        lines.append(f'| {label} | {r["num_success"]}/{r["n_scenes"]} | {1000*r["mean_destination_error_m"]:.1f} | {1000*r["median_destination_error_m"]:.1f} |')
    lines += ['','The nominal reference used a stationary bin. Each other row used the same 60 perturbed scenes. All-trial means include grasp failures. The full analysis checks each outcome against the trace and pairs the pre-move states across controllers.','',
              '## Changing camera color','',
              f'With the same color-shifted image and the same smooth controller, standard training placed the cube successfully in {shifted["standard_successes"]}/60 scenes. Broader appearance augmentation placed it successfully in {shifted["augmented_successes"]}/60. Mean placement error was {shifted["standard_mean_error_mm"]:.1f} mm and {shifted["augmented_mean_error_mm"]:.1f} mm, respectively. The paired difference was {shifted["augmented_minus_standard_error_mm"]:.1f} mm (95% interval {shifted["paired_95_percent_interval_error_mm"][0]:.1f} to {shifted["paired_95_percent_interval_error_mm"][1]:.1f} mm).','',
              'The images received a global 120-degree hue shift before inference. Geometry and physics were fixed. The augmentation included hue variations during training. These 120 rollouts reuse the original 60 scene identities. This paired test does not measure transfer to another camera or a physical robot.','']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    make()
