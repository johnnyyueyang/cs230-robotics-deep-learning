"""Produce a human-readable quantitative index from the final verified outputs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results'


def load(relative):
    return json.loads((RESULTS/relative).read_text())


def corrected_results():
    """Lead with the completed intervention; never aggregate partial physics."""
    analysis = load('vision_corrected/analysis.json')
    verification = load('vision_corrected/verification.json')
    assert verification['status'] == 'PASS'
    fresh = analysis['fresh_test']
    assert fresh['n_physical_scenes'] == 60
    lines = ['## Corrected training images: fresh 60-scene evaluation', '',
        'The same 27,849-parameter heatmap network receives 1,520 optimizer updates for every data/augmentation condition, with three seeds. Checkpoints minimize error on the same corrected 960-image validation set. Static and corrected 1,200-image sets have identical target coordinates and requested pose schedules; the corrected renderer actually propagates the arm pose. The 4,800-image set tests additional coverage at the same update budget.', '',
        '| Training images / augmentation | Clean train (mm) | Corrected validation (mm) | Fresh clean (mm) | Fresh hue shift (mm) |',
        '|---|---:|---:|---:|---:|']
    for augmentation in ['mild', 'broad']:
        for dataset, label in [('static1200', 'Static 1,200'), ('corrected1200', 'Corrected 1,200'), ('corrected4800', 'Corrected 4,800')]:
            arm = f'{dataset}_{augmentation}'
            tr = analysis['training'][arm]
            clean = fresh['all_methods_and_conditions'][arm+'__neutral']['mean_mm']
            hue = fresh['all_methods_and_conditions'][arm+'__hue_shift']['mean_mm']
            lines.append(f'| {label} / {augmentation} | {tr["selected_train_clean_mm"]["mean"]:.2f} | {tr["selected_validation_clean_mm"]["mean"]:.2f} | {clean:.2f} | {hue:.2f} |')
    delta = fresh['paired_contrasts']['neutral']['coverage_correction_broad']
    lo, hi = delta['paired_scene95_mm']
    lines += ['', f'The equal-size broad-augmentation correction changes clean error by {delta["mean_difference_mm"]:.2f} mm (paired 95% interval {lo:.2f} to {hi:.2f} mm). Seed errors are averaged within each scene before 10,000 scene-bootstrap resamples; intervals condition on the fitted seeds. All predictions are retained without clipping. Full warm/dim, hue, and desaturation results and both non-neural controls are in `results/vision_corrected/analysis.json` and `results/vision_corrected/geometry/evaluation.json`.', '',
        'Corrected coverage does not make mild augmentation robust to color changes. Two broad corrected-4,800 seeds still improved by more than 10% during the final training quarter. The prespecified longer-budget extension was stopped by a new delivery deadline before fresh-test access; its partial fits are excluded. All reported models retain the complete common 1,520-update budget. Full convergence is not established.', '',
        'Training used 40 source robot-pose groups and validation ten disjoint groups. The 4,800 images do not add human operators. See `results/verification/final_learning_audit.json` for the curve diagnosis and `results/vision_corrected/corrected_learning.pdf` for the figure.', '',
        '### Appearance controls on the same fresh views', '',
        '| Goal estimator | Clean (mm) | Warm/dim (mm) | Hue (mm) | Desaturated (mm) |',
        '|---|---:|---:|---:|---:|']
    geometry = load('vision_corrected/geometry/evaluation.json')
    conditions = ['neutral', 'warm_dim', 'hue_shift', 'desaturated']
    for arm, label in [('corrected4800_mild', 'Corrected 4,800 / mild'), ('corrected4800_broad', 'Corrected 4,800 / broad'), ('cyan_corrected4800', 'Cyan segmentation')]:
        values = [fresh['all_methods_and_conditions'][f'{arm}__{c}']['mean_mm'] for c in conditions]
        lines.append(f'| {label} | '+' | '.join(f'{v:.2f}' for v in values)+' |')
    lines.append('| Saturation geometry | '+' | '.join(f'{geometry["metrics"][c]["mean_mm"]:.2f}' for c in conditions)+' |')
    lines += ['', 'The color transformations are applied offline to a fixed camera view. The full hue turn is within broad augmentation support. These are localization errors, not physical placement errors or real-camera transfer measurements.', '',
        '## Fresh contact-physics comparison', '']
    physical_path = RESULTS/'sim/corrected_test/analysis.json'
    if physical_path.exists():
        physical = load('sim/corrected_test/analysis.json')
        labels = [('frozen', 'Frozen original goal'), ('oracle_smooth', 'Smooth update, supplied true goal'),
            ('static_mild_clean', 'Static 1,200 / mild'), ('corrected4800_mild_clean', 'Corrected 4,800 / mild'),
            ('static_broad_clean', 'Static 1,200 / broad'), ('corrected4800_broad_clean', 'Corrected 4,800 / broad')]
        assert physical['passed'] and physical['retained_rollouts'] == 360 and physical['independent_scene_count'] == 60
        assert set(physical['methods']) == {key for key, _ in labels}
        assert all(r['n'] == 60 for r in physical['methods'].values())
        lines += ['Six conditions use the same 60 newly generated scenes (seed 2026120412), for 360 retained executions. The camera arms use prespecified seed zero and the same smooth controller. These trials are separate from the earlier 720 executions below.', '',
            '| Fresh robot condition | Successful scenes | All-trial mean placement error (mm) | Median (mm) |',
            '|---|---:|---:|---:|']
        for key, label in labels:
            row = physical['methods'][key]
            lines.append(f'| {label} | {row["num_success"]}/60 | {1000*row["mean_error_m"]:.2f} | {1000*row["median_error_m"]:.2f} |')
        lines += ['', 'The analysis recomputes success and final error from physical states and checks all 481 observed pre-event samples, physical prefix states, and commanded prefixes for exact pairing. Failed grasps remain in the mean. The two planned fresh hue-physics arms were removed under the deadline amendment before any fresh camera-driven physical outcomes were available; fresh hue results above are image-only. Selected video replays are excluded.', '']
    else:
        lines += ['The fresh six-condition cohort is still being verified. No partial success statistics are included. Rerun `python src/make_result_index.py` after `results/sim/corrected_test/analysis.json` passes the complete 360-rollout audit.', '']
    lines += ['## Earlier cohorts: separate evidence', '',
        'The following human forecast and earlier 600+120 robot studies are preserved. Their scene identities, model-selection histories, and questions differ from the fresh corrected-data intervention; do not pool their trials or treat them as additional independent fresh scenes.', '']
    return lines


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
    ] + corrected_results() + [
        '### Forecasting human motion',
        '',
        'The model sees the first half of each movement. All methods predict the same 49 future samples. Errors give each recording equal weight. Seed-specific squared errors are averaged within each recording before computing the root mean squared error in centimeters; predictions are not ensembled.',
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
              '### Earlier bin localization and physical placement','',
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
              '### Earlier camera-color intervention','',
              f'With the same color-shifted image and the same smooth controller, standard training placed the cube successfully in {shifted["standard_successes"]}/60 scenes. Broader appearance augmentation placed it successfully in {shifted["augmented_successes"]}/60. Mean placement error was {shifted["standard_mean_error_mm"]:.1f} mm and {shifted["augmented_mean_error_mm"]:.1f} mm, respectively. The paired difference was {shifted["augmented_minus_standard_error_mm"]:.1f} mm (95% interval {shifted["paired_95_percent_interval_error_mm"][0]:.1f} to {shifted["paired_95_percent_interval_error_mm"][1]:.1f} mm).','',
              'The images received a global 120-degree hue shift before inference. Geometry and physics were fixed. The augmentation included hue variations during training. These 120 rollouts reuse the original 60 scene identities. This paired test does not measure transfer to another camera or a physical robot.','']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    make()
