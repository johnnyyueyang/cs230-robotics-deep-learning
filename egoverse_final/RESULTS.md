# Measured results

Human errors measure the distance between a forecast and the recorded hand. Robot errors measure the final horizontal distance from the cube center to the bin center. Lower values are better for each, and their scales describe different tasks.

## Forecasting human motion

The model sees the first half of each movement. All methods predict the same 49 future samples. Errors give each recording equal weight. Neural seeds are averaged within the recording before computing the root mean squared error in centimeters.

| Held-out laboratory | Recordings | Straight path | Ridge on latest position | Feedforward network | Recurrent network |
|---|---:|---:|---:|---:|---:|
| WANG | 15 | 4.36 | 4.66 | 4.53 | 4.61 |
| SONG | 16 | 4.01 | 3.94 | 3.94 | 4.02 |
| ETH | 19 | 5.45 | 3.67 | 4.77 | 3.94 |
| RL2 | 30 | 3.60 | 2.25 | 2.63 | 2.73 |

The original endpoint model scored 6.42 cm on this same second-half horizon in the primary Wang split. See `results/learning/analysis.json` for recording-paired confidence intervals and all four observation fractions.

## Bin localization and physical placement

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

## Changing camera color

With the same color-shifted image and the same smooth controller, standard training placed the cube successfully in 0/60 scenes. Broader appearance augmentation placed it successfully in 50/60. Mean placement error was 824.8 mm and 59.4 mm, respectively. The paired difference was -765.4 mm (95% interval -954.2 to -599.9 mm).

The images received a global 120-degree hue shift before inference. Geometry and physics were fixed. The augmentation included hue variations during training. These 120 rollouts reuse the original 60 scene identities. This paired test does not measure transfer to another camera or a physical robot.
