# Measured results

Human errors measure the distance between a forecast and the recorded hand. Robot errors measure the final horizontal distance from the cube center to the bin center. Lower values are better for each, and their scales describe different tasks.

## Corrected training images: fresh 60-scene evaluation

The same 27,849-parameter heatmap network receives 1,520 optimizer updates for every data/augmentation condition, with three seeds. Checkpoints minimize error on the same corrected 960-image validation set. Static and corrected 1,200-image sets have identical target coordinates and requested pose schedules; the corrected renderer actually propagates the arm pose. The 4,800-image set tests additional coverage at the same update budget.

| Training images / augmentation | Clean train (mm) | Corrected validation (mm) | Fresh clean (mm) | Fresh hue shift (mm) |
|---|---:|---:|---:|---:|
| Static 1,200 / mild | 2.61 | 12.04 | 9.74 | 2032.24 |
| Corrected 1,200 / mild | 2.49 | 2.45 | 3.77 | 2001.88 |
| Corrected 4,800 / mild | 2.37 | 2.17 | 3.64 | 1988.53 |
| Static 1,200 / broad | 6.93 | 93.84 | 87.75 | 81.59 |
| Corrected 1,200 / broad | 6.13 | 5.92 | 5.08 | 4.60 |
| Corrected 4,800 / broad | 6.19 | 5.62 | 4.10 | 4.11 |

The equal-size broad-augmentation correction changes clean error by -82.68 mm (paired 95% interval -95.30 to -69.87 mm). Seed errors are averaged within each scene before 10,000 scene-bootstrap resamples; intervals condition on the fitted seeds. All predictions are retained without clipping. Full warm/dim, hue, and desaturation results and both non-neural controls are in `results/vision_corrected/analysis.json` and `results/vision_corrected/geometry/evaluation.json`.

Corrected coverage does not make mild augmentation robust to color changes. Two broad corrected-4,800 seeds still improved by more than 10% during the final training quarter. The prespecified longer-budget extension was stopped by a new delivery deadline before fresh-test access; its partial fits are excluded. All reported models retain the complete common 1,520-update budget. Full convergence is not established.

Training used 40 source robot-pose groups and validation ten disjoint groups. The 4,800 images do not add human operators. See `results/verification/final_learning_audit.json` for the curve diagnosis and `results/vision_corrected/corrected_learning.pdf` for the figure.

### Appearance controls on the same fresh views

| Goal estimator | Clean (mm) | Warm/dim (mm) | Hue (mm) | Desaturated (mm) |
|---|---:|---:|---:|---:|
| Corrected 4,800 / mild | 3.64 | 26.36 | 1988.53 | 446.46 |
| Corrected 4,800 / broad | 4.10 | 5.74 | 4.11 | 4.98 |
| Cyan segmentation | 4.07 | 156.68 | 168.47 | 156.68 |
| Saturation geometry | 26.23 | 95.62 | 26.23 | 25.63 |

The color transformations are applied offline to a fixed camera view. The full hue turn is within broad augmentation support. These are localization errors, not physical placement errors or real-camera transfer measurements.

## Fresh contact-physics comparison

Six conditions use the same 60 newly generated scenes (seed 2026120412), for 360 retained executions. The camera arms use prespecified seed zero and the same smooth controller. These trials are separate from the earlier 720 executions below.

| Fresh robot condition | Successful scenes | All-trial mean placement error (mm) | Median (mm) |
|---|---:|---:|---:|
| Frozen original goal | 16/60 | 139.98 | 139.12 |
| Smooth update, supplied true goal | 57/60 | 30.13 | 6.05 |
| Static 1,200 / mild | 57/60 | 35.25 | 10.58 |
| Corrected 4,800 / mild | 57/60 | 34.10 | 9.17 |
| Static 1,200 / broad | 46/60 | 82.17 | 54.38 |
| Corrected 4,800 / broad | 57/60 | 29.94 | 6.09 |

The analysis recomputes success and final error from physical states and checks all 481 observed pre-event samples, physical prefix states, and commanded prefixes for exact pairing. Failed grasps remain in the mean. The two planned fresh hue-physics arms were removed under the deadline amendment before any fresh camera-driven physical outcomes were available; fresh hue results above are image-only. Selected video replays are excluded.

## Earlier cohorts: separate evidence

The following human forecast and earlier 600+120 robot studies are preserved. Their scene identities, model-selection histories, and questions differ from the fresh corrected-data intervention; do not pool their trials or treat them as additional independent fresh scenes.

### Forecasting human motion

The model sees the first half of each movement. All methods predict the same 49 future samples. Errors give each recording equal weight. Seed-specific squared errors are averaged within each recording before computing the root mean squared error in centimeters; predictions are not ensembled.

| Held-out laboratory | Recordings | Straight path | Ridge on latest position | Feedforward network | Recurrent network |
|---|---:|---:|---:|---:|---:|
| WANG | 15 | 4.36 | 4.66 | 4.53 | 4.61 |
| SONG | 16 | 4.01 | 3.94 | 3.94 | 4.02 |
| ETH | 19 | 5.45 | 3.67 | 4.77 | 3.94 |
| RL2 | 30 | 3.60 | 2.25 | 2.63 | 2.73 |

The original endpoint model scored 6.42 cm on this same second-half horizon in the primary Wang split. See `results/learning/analysis.json` for recording-paired confidence intervals and all four observation fractions.

### Earlier bin localization and physical placement

The validation-selected neural estimator (heatmap_0) had mean horizontal localization error 6.37 mm across the 60 post-move images. Color segmentation scored 2.58 mm. Keeping the previous goal scored 120.0 mm.

| Robot condition | Successful scenes | Mean placement error (mm) | Median (mm) |
|---|---:|---:|---:|
| Stationary bin reference | 59/60 | 14.2 | 5.7 |
| Follow original path after move | 18/60 | 124.5 | 136.5 |
| Immediate shift | 56/60 | 24.6 | 5.9 |
| Smooth shift, supplied goal | 59/60 | 15.7 | 6.3 |
| Straight continuation, supplied goal | 59/60 | 15.2 | 6.0 |
| Mean human path, supplied goal | 59/60 | 16.2 | 6.3 |
| Learned continuation, supplied goal | 59/60 | 15.7 | 5.8 |
| Smooth shift, camera goal | 59/60 | 17.0 | 6.7 |
| Smooth shift, color segmentation | 59/60 | 16.7 | 6.9 |
| Learned continuation, camera goal | 59/60 | 17.4 | 7.0 |

The nominal reference used a stationary bin. Each other row used the same 60 perturbed scenes. All-trial means include grasp failures. The full analysis checks each outcome against the trace and pairs the pre-move states across controllers.

### Earlier camera-color intervention

With the same color-shifted image and the same smooth controller, standard training placed the cube successfully in 0/60 scenes. Broader appearance augmentation placed it successfully in 50/60. Mean placement error was 824.8 mm and 59.4 mm, respectively. The paired difference was -765.4 mm (95% interval -954.2 to -599.9 mm).

The images received a global 120-degree hue shift before inference. Geometry and physics were fixed. The augmentation included hue variations during training. These 120 rollouts reuse the original 60 scene identities. This paired test does not measure transfer to another camera or a physical robot.
