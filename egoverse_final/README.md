# Visual goals for human-to-robot motion transfer

This study asks what a robot gains from seeing part of a movement and from seeing where its destination moved. The first experiment predicts the second half of a human hand trajectory using tracked EgoVerse hand positions. The second renders a Franka robot carrying a cube in Isaac Sim. The bin moves halfway through transport, after the robot has already grasped the cube.

The final revision tests a concrete failure in the camera training pipeline. The original collector changed requested joint positions while the rendered arm remained nearly static. The repaired collector advances controlled physics steps and verifies the realized joint positions. The bin labels and first 1,200 training draws stay identical, allowing a direct comparison of the data correction.

## Corrected calibration study

`data/vision_corrected` contains 4,800 training images and 960 validation images. Training poses come from 40 earlier robot trajectories. Validation uses 10 different trajectories. The additional images increase camera coverage; they do not add human operators or new tasks. The source human data still contain 1,214 accepted motion segments from five operators.

The visual experiment compares the original 1,200 images with the first 1,200 corrected images and all 4,800 corrected images. Each dataset receives mild color gains or broad color augmentation. Every condition uses the same 27,849-parameter convolutional network, three random seeds, and 1,520 gradient updates. All models use the same corrected validation set to choose checkpoints. Physical execution fixes seed zero before opening the new test images.

`results/vision_corrected/protocol.json` records the design. `training_history.json` contains comparable clean training and validation errors. The augmented minibatch loss is stored separately. `selection_frozen.json` records deployment choices before evaluation. `fresh_predictions.npz` retains every prediction, including failures and coordinates outside the workspace.

On 60 fresh views, the equal-size correction reduces broad-model mean localization error from 87.75 to 5.08 mm across three seeds; increasing the corrected set to 4,800 images gives 4.10 mm. Corrected broad models retain 4.11 mm error under the fixed hue shift, while mildly augmented models still fail badly under that shift. `RESULTS.md` gives the paired uncertainty, controls, and separate physical outcomes. These localization numbers measure a fixed simulated camera, not real-world transfer.

The new contact-physics study uses 60 fresh scenes with seed 2026120412. Six conditions share the initial human-trained path and the same grasp. Four conditions use camera estimates with an identical smooth correction rule. The remaining controls retain the old destination or receive the true moved destination. These 360 executions are separate from the earlier 720 final-project executions. A tighter delivery deadline removed the two planned fresh hue-physics conditions before any fresh camera-driven physical outcomes were available. The fresh image-only appearance tests remain complete, and the earlier hue-physics study remains a separate result.

To repeat the new fits and evaluate the saved test views, run the following from the unpacked `egoverse_final` folder. The wrapper writes a separate results directory and preserves the delivered checkpoints:

```shell
python src/vision/reproduce_corrected.py freeze --output-dir results/vision_corrected_reproduced
python src/vision/reproduce_corrected.py fit --output-dir results/vision_corrected_reproduced
python src/vision/reproduce_corrected.py evaluate --output-dir results/vision_corrected_reproduced --scenes results/sim/inputs_corrected/test.npz
python src/vision/analyze_corrected.py --output-dir results/vision_corrected_reproduced
python src/vision/verify_corrected.py --output-dir results/vision_corrected_reproduced
```

The `freeze` command creates a new protocol in the reproduction directory and refuses to replace one. Evaluation defaults to the included 60 fresh test views; use `--images PATH` to evaluate a newly rendered copy. `results/vision_corrected/verification.json` audits the delivered study. `RESULTS.md` leads with its complete comparisons and keeps earlier cohorts separate.

All eighteen fits took 470.19 seconds including full clean metrics. Two broadly augmented corrected-data seeds were still improving at the final budget. A prespecified 3,040-update extension began but was stopped under the new delivery deadline before fresh-test access. Its partial outputs are excluded from this release and from model selection, metrics, and deployment. The complete common 1,520-update study does not establish full optimization convergence.

Regenerating the images requires Isaac Sim 4.5 and `src/vision/collect_corrected.py`; its output must be a new directory. The actual contact benchmark is distinct from this visual-only calibration collector. For fresh-scene physics, use `src/sim/run_experiment_corrected.py` with an empty `--output` directory. Run `--methods frozen smooth_correction --capture-shift` for the two controls; run `--methods vision_smooth --vision-predictions PATH` separately for each of the four clean goal files. Those files are `clean_static_mild_goals.npz`, `clean_corrected4800_mild_goals.npz`, `clean_static_broad_goals.npz`, and `clean_corrected4800_broad_goals.npz` in the selected vision results directory. `--python PATH` and `--temp-dir PATH` select the installed Isaac interpreter and temporary directory. The delivered six-condition audit is `results/sim/corrected_test/analysis.json`; individual new output groups can be checked with `python src/sim/analyze_corrected.py --folder PATH --split test`. See the simulator instructions for additional settings.

The paper explains the measured results and their limitations. `results/verification/scope_and_learning_audit.json` compares the scope with three official CS230 projects and documents the original learning-curve diagnosis. It does not predict a grade or establish state-of-the-art robotics performance.

## Earlier data and comparison studies

- `results/learning/causal_dataset.npz` contains 1,214 transport segments, with recording identifiers and four observation fractions. `data_protocol.json` records the source hashes and the tests for access to future motion. The primary split contains 1,039 training segments, 82 validation segments and 93 test segments.
- `results/learning/analysis.json` contains four held-out laboratory comparisons. `verification.json` records checks on the exported predictions and weights. The `segmentation_audit` directory contains the independent training-recording review.
- `data/vision` holds 1,200 training and 240 validation camera examples. The red, green and blue image arrays are unsigned bytes with shape (N, 120, 160, 3). Each label is the bin center's horizontal world position in meters. The arm poses requested by the renderer came from disjoint groups of scenes in each split. An audit found little variation in the visible upper arm despite these requests.
- `results/vision` contains both camera estimators, baselines and per-scene predictions. `results/appearance` contains the separate color and lighting robustness experiment. `results/sim/inputs` freezes eight development scenes and 60 test scenes.
- `results/sim/test` holds simulation outcomes. A scene is the unit of comparison. Success requires a lifted cube to come to rest inside the displaced bin. Failed grasps count as failures. The unchanged-bin arm is a reference for ordinary grasp-and-place performance.
- `report` holds the technical paper. `media/final_demo.mp4` opens with two EgoVerse examples actually used for training, then shows fresh scene zero succeeding with the corrected-4,800 broad model and the lowest-ID failed fresh scene under that same model. These success/failure clips use different initial scenes; they are not a paired counterfactual. `media/paired_goal_update/final_demo.mp4` separately compares corrected-broad and frozen-goal behavior on the same fresh scene zero. Credits identify the source recordings and physical traces. Robot videos replay frozen, previously predicted goals; they do not demonstrate live camera inference.

## Reproduce

The local artifact already has its inputs. In the GitHub distribution run `python reproduce.py` first to unpack the same directory layout, then enter `egoverse_final`. Use Python 3.11 with the dependencies in `requirements.txt` plus PyTorch. The experiment used PyTorch 2.11.0 with CUDA 12.8. Isaac Sim 4.5 runs in a separate Python 3.10 environment. A new checkout is recommended because training commands write results into the checkout.

```shell
python src/learning/run_experiments.py
python src/learning/analyze.py
python src/learning/verify_protocol.py
python src/vision/check_alignment.py data/vision --out results/vision
python src/vision/learn_heatmap.py fit
python src/vision/learn_goal.py fit
python src/vision/select_estimator.py
```

The first command trains both motion networks with three seeds in four laboratory rotations. For the primary split only, add `--folds wang`. The vision commands fit both neural families on calibration images, compare mean validation error, and fix the selected family's seed zero for robot execution.

To regenerate the causal inputs from the source recordings, run `python ../egoverse_milestone/src/download_data.py`, then `python src/learning/prepare_data.py`. The downloader verifies the original files using the pinned checksums. The existing processed segment definitions keep this reproduction on the same task as the milestone.

The earlier physical test uses the production entry point `src/sim/run_dynamic_final.py`, launched by `src/sim/run_experiment.py`. Select an empty output directory for a new run. First capture the destination after its move in every smooth-correction scene. The estimator uses that event-time view before the controllers diverge. Run the following with the ordinary training environment after rendering the images. The evaluation scripts default to `results/sim/test/smooth_correction`.

```shell
python src/vision/learn_goal.py evaluate
python src/vision/learn_heatmap.py evaluate
python src/vision/score_images.py
```

The resulting `robot_goals.npz` and `color_robot_goals.npz` contain coordinates indexed by trial. These are the inputs to the matched simulation runs. The robot executes the learned human motion for transport, with scripted grasp and release. One updated view is available at a known time. See the detailed simulator instructions in `src/sim/README.txt` for the interpreter options, methods and physics settings.

Use the standalone `src/vision/predict_rgb.py` to estimate the bin center from one camera image. It requires an RGB file and the frozen heatmap weights. It receives no simulator coordinates. The separate live replay invokes the same helper after capture.

The earlier live trial used scene zero of the earlier scene cohort. It captured its own image, invoked the visual model, then used the estimated goal and the robot's observed motion to predict the remaining path. The cube stopped 3.46 mm from the displaced bin center. The simulator paused during inference. That demonstration is archived at `media/previous_live_demo/final_demo.mp4`; it is separate from the corrected-data movie. See `results/sim/live_demo/verification.json` for its timing and comparison with the earlier benchmark trace.

The appearance study holds the camera geometry and controller fixed. It changes the rendered image after capture. The primary comparisons cover a warmer and dimmer view, a global hue rotation and lower saturation. The hue condition also feeds the physical controller. To reproduce the entire experiment in a separate directory, use `python src/vision/reproduce_appearance.py ACTION --output results/appearance_reproduced` with these actions in order: `freeze`, `fit`, `freeze-physics`, `evaluate`, `verify`, `export`. This creates a fresh protocol with platform-native paths and preserves the delivered results. The captured post-move inputs and rendering metadata are included.

The benchmark fixes camera pose, object type and task phase. It measures a component of human-to-robot transfer in simulation. See `data/LICENSES.txt` for data attribution and reuse.

## Renderer check

The earlier camera study used calibration images rendered after setting joint positions. The arm barely changed its visible pose. A separate paired diagnostic reused the exact bin centers and requested poses, then commanded the joints and advanced two physics steps before capture. The arm moved visibly. On 60 matched validation images, mean error of the original seed-zero detector rose from 2.49 to 12.62 mm. The broadly augmented detector rose from 5.91 to 54.56 mm. The classical cyan detector rose from 2.78 to 4.10 mm. That earlier benchmark retains its original weights; the corrected-data study above trains separate models.

To rerun the diagnostic in Isaac Sim, use `src/vision/collect_images.py --pose-steps 2 --train 60 --val 60 --output results/vision_pose_diagnostic_new`. Evaluate the frozen estimators with `python src/vision/diagnose_articulation.py --advanced results/vision_pose_diagnostic_new`. The side-by-side images and exact coordinates are in `results/vision_pose_diagnostic`.
