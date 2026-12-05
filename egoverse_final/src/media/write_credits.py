"""Write attribution and distinguish illustrative replays from benchmark samples."""
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--media',type=Path,default=ROOT/'media')
    args=parser.parse_args()
    prior=ROOT.parent/'egoverse_milestone'
    origin=json.loads((prior/'results/video_showcase/training_sources.json').read_text())
    run=json.loads((args.media/'video_verification.json').read_text())
    rows=['EgoVerse training examples and physical robot outcomes','',
          'EgoVerse consortium. EgoVerse: An Egocentric Human Dataset for Robot Learning from Around the World.',
          'Dataset: https://egoverse.ai/','Paper: https://arxiv.org/abs/2604.07607',
          'Human source footage and adapted excerpts: Creative Commons Attribution-ShareAlike 4.0.',
          'https://creativecommons.org/licenses/by-sa/4.0/','',
          'The opening shows two recordings in the primary motion-training split. The model learns from tracked hand positions; the video illustrates those source movements. The excerpts include brief action context and play at half speed.']
    for record in origin['records']:
        rows += ['',f'{record["lab"].upper()} recording {record["episode"]}, training segment {record["global_segment_index"]}.',
                 f'Original interval {record["clip_start_s"]:.3f} to {record["clip_end_s"]:.3f} seconds.',
                 f'Source {record["source_uri"]}. SHA-256 {record["source_video_sha256"]}.']
    rows += ['', 'NVIDIA Isaac Sim 4.5 renders the Franka robot and computes object contact.',
             f'Success scene: {run["scene_id"]}. Failure scene: {run["failure_scene_id"]}. Frozen test seed: {run["test_scene_seed"]}.',
             f'Comparison: {run["comparison"]}.',
             f'Success placement error: {run["success_destination_error_mm"]:.2f} mm. Failure placement error: {run["failure_destination_error_mm"]:.2f} mm.',
             'The revised camera model uses corrected calibration data and broad color augmentation. These clips replay its exact frozen benchmark predictions from the event-time camera image; they do not claim live inference during video capture.',
             'The motion model was trained on EgoVerse. Approach, grasp and release remain programmed. Contact physics determines the cube motion.',
             'The main movie uses predesignated scene zero for success and the lowest-numbered failed scene for the same deployed system. The separate paired comparison uses scene zero with an updated goal versus the frozen old goal.',
             'Robot clips play at simulation speed with a short final hold. Replays add no independent evaluation scenes. The sidecar metadata retain source hashes and decoded frame counts.', '']
    (args.media/'CREDITS.txt').write_text('\n'.join(rows),encoding='utf-8')


if __name__=='__main__':main()
