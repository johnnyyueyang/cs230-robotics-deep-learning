DYNAMIC-GOAL ISAAC EXPERIMENT

run_dynamic_final.py reuses the verified Isaac4.5 Franka scene, contact grasp, joint
gains, friction, IK,240Hz physics and scripted approach/release phases from the
milestone. New scenes and shifts are frozen by export_scenes.py. No cube pose,
velocity, force or attachment is changed during an episode. Static bin poses
change once at2s into a4s transport as an external task perturbation. Cube/bin
AABBs must be disjoint before and after relocation. This is an instantaneous
target relocation test, not a simulation of another agent pushing the bin.

All methods use the same frozen EgoVerse endpointBC seed0 path before the event.
nominal_reference leaves the bin stationary and is reported separately.
frozen follows the original path despite the shifted goal.
abrupt_switch translates the entire remaining target path by the goal shift.
smooth_correction adds a quintic correction over the remaining interval.
line_replan joins measured current TCP to the new goal with a straight line.
mean_replan adds the training-set mean human residual to that remaining line.
prefix_replan predicts the suffix from the causal observed robot TCP prefix,
using a human-motion model selected on independent human validation data.
vision_smooth uses the same smooth rule but a camera-estimated new goal.
vision_color uses the same rule with the non-neural color estimator.
vision_prefix composes the camera-estimated goal with the causal prefix model.

Initial object/goal and robot state are supplied. Updated goal is oracle except
in the three vision arms. Only transport is learned; grasp/release/IK are scripted.
All-trial errors include grasp failures; conditional-grasp results are secondary.
Sixty test scenes have balanced8/12/16cm shifts. Eight development scenes and a
two-scene implementation pilot are excluded from test statistics. The early
stale-RGB/interrupted development attempt is retained and explicitly excluded.

PHYSICS AND RENDERING
Every rollout step uses world.step(render=False). Captures use world.render()
with asserted zero physics-time advance. Before labeled stills,12renders flush
the RTX temporal pipeline; a single render after many unrendered physics steps
was verified to return stale imagery. Videos are raw960x720,24fps, without text.
PhysX dynamics are CPU; CUDA policy training and D3D12 RTX rendering use GPU.

REPRODUCTION (from the final artifact folder)
  python src/sim/run_experiment.py --dry-run
  python src/sim/run_experiment.py --split development --capture-shift
  python src/sim/run_experiment.py --split test --capture-shift
  python src/sim/run_experiment.py --split test --workers 1 --methods prefix_replan --prefix-module src/learning/predict.py --prefix-checkpoint checkpoints/learning/wang/prefix_mlp_seed0.npz
Use --workers 1 (with a space) to run one Isaac app at a time. The runner defaults
to two apps and separate results/sim/reproduced outputs, refusing existing method
folders. --python and --temp-dir select an existing isolated Isaac installation.
Use analyze_dynamic.py --folder PATH --split test to verify/aggregate completed
method folders. Do not count selected video replays as new benchmark trials.

LIVE PERCEPTION DEMONSTRATION
run_live_demo.py is separate from the immutable benchmark. At the event it
captures a current camera image, invokes src/vision/predict_rgb.py using the
training Python interpreter, and feeds the returnedXY to the learned prefix
controller. The helper receives only an image and frozen vision checkpoint.
Specify --vision-checkpoint results/vision/heatmap_seed0.pt, --prefix-module
src/learning/predict.py, --prefix-checkpoint checkpoints/learning/wang/prefix_mlp_seed0.npz,
--methods vision_prefix --split test --trials 0 --video. --fit-python selects the
training interpreter. --vision-predictions results/vision/robot_goals.npz is an
optional comparison reference; it does not drive the live control action.
Physics pauses while the cold inference subprocess runs. Both wall time and
zero physics-time advancement are recorded; this is not a real-time claim.

PROVENANCE
run_dynamic.py/controllers.py preserve the development implementation. The
production source and checkpoint hashes are in results/sim/protocol_final.json.
Interrupted setup outputs are retained but excluded wholesale from metrics and
vision inputs. A legacy per-trialIK text field is overbroad about unmodified
paths; feedback modifications are explicitly defined above and every actual
transport target is saved. The final analysis/protocol clarify this field.

LOCAL ENVIRONMENT
Isaac Sim4.5.0.0 / Python3.10.22 via D:/CodexEgoVerseWork/i/python.exe.
The short junction avoids Windows DLL path limits. Process TEMP/TMP use
D:/CodexEgoVerseWork/temp. An existing task cache onD is reused; missing extension
links were restored in this final-project session. No driver/registry changes.
SimulationApp flags: --/app/vulkan=false --/renderer/multiGpu/enabled=false
--/renderer/activeGpu=0. The official NVIDIA Franka USD is fetched by URL recorded
in each result; asset redistribution is not included. No cloud resources used.

APPEARANCE ROBUSTNESS EXTENSION
The two separate60-scene appearance cohorts reuse the frozen vision_smooth
controller and identical scenes. The sensor images receive a globalHSV hue
rotation of1/3turn; physical bin geometry/materials do not change. Predictions
from standard and broadly augmented seed0vision models are supplied unchanged,
including unreachable predictions. This is a simulated camera-color shift,
not evidence of transfer to real unseen objects. These120rollouts are separate
from the ten-arm600-rollout core benchmark.
  python src/sim/run_experiment.py --split test --workers 1 --methods vision_smooth --vision-predictions results/appearance/novel_hue_standard_goals.npz --output results/sim/reproduced/appearance_standard
  python src/sim/run_experiment.py --split test --workers 1 --methods vision_smooth --vision-predictions results/appearance/novel_hue_augmented_goals.npz --output results/sim/reproduced/appearance_augmented

COMPUTE RECORD
results/sim/compute_provenance.json contains measured orchestration intervals,
per-worker occupancy, development/selected-video timings separately, hardware,
process-closure checks and hashes. collect_compute.py regenerates this record
from the archived orchestration files without running physics. The600core and
120appearance rollouts finished within an observed44m14.36s interval; overlapping
process times must not be summed and described as elapsed time. This interval
excludes earlier data preparation, training, development and calibration work.
A documented device-wide memory sample during two concurrent Isaac apps was
4445MiB; it is not a continuously measured peak. Every owned simulation process
had exited at final collection; no cloud instances were provisioned.
