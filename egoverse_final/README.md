# Human motion and visual goal updates for a robot arm

This study asks what a robot gains from seeing part of a movement and from seeing where its destination moved. The first experiment predicts the second half of a human hand trajectory using tracked EgoVerse wrist positions. The second renders a Franka robot carrying a cube in Isaac Sim. The bin moves halfway through transport, after the robot has already grasped the cube.

## Data and outputs

- `results/learning/causal_dataset.npz` contains 1,214 transport segments, with recording identifiers and four observation fractions. `data_protocol.json` records the source hashes and the tests for access to future motion. The primary split contains 1,039 training segments, 82 validation segments and 93 test segments.
- `results/learning/analysis.json` contains four held-out laboratory comparisons. `verification.json` records checks on the exported predictions and weights. The `segmentation_audit` directory contains the independent training-recording review.
- `data/vision` holds 1,200 training and 240 validation camera examples. The red, green and blue image arrays are unsigned bytes with shape (N, 120, 160, 3). Each label is the bin center's horizontal world position in meters. Robot pose source scenes are disjoint across calibration splits.
- `results/vision` contains both camera estimators, baselines and per-scene predictions. `results/appearance` contains the separate color and lighting robustness experiment. `results/sim/inputs` freezes eight development scenes and 60 test scenes.
- `results/sim/test` holds simulation outcomes. A scene is the unit of comparison. Success requires a lifted cube to come to rest inside the displaced bin. Failed grasps count as failures. The unchanged-bin arm is a reference for ordinary grasp-and-place performance.
- `report` holds the technical paper. `media` holds the supplementary movie and its source credits. Human training examples appear first. The two robot clips show the same held-out initial scene.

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

The physical test has a separate entry point at `src/sim/run_dynamic.py`. Select an empty output directory for a new run. First capture the destination after its move in every smooth-correction scene. The estimator uses that event-time view before the controllers diverge. Run the following with the ordinary training environment after rendering the images. The evaluation scripts default to `results/sim/test/smooth_correction`.

```shell
python src/vision/learn_goal.py evaluate
python src/vision/learn_heatmap.py evaluate
python src/vision/score_images.py
```

The resulting `robot_goals.npz` and `color_robot_goals.npz` contain coordinates indexed by trial. These are the inputs to the matched simulation runs. The robot executes the learned human motion for transport, with scripted grasp and release. One updated view is available at a known time. See the detailed simulator instructions in `src/sim/README.txt` for the interpreter options, methods and physics settings.

The benchmark fixes camera pose, object type and task phase. It measures a component of human-to-robot transfer in simulation. See `data/LICENSES.txt` for data attribution and reuse.
