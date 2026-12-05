"""Unpack the CS230 source/data checkout and verify the main saved artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile
import numpy as np


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def unpack(repo, output):
    checksums = json.loads((repo / 'calibration_checksums.json').read_text())
    for name, expected in checksums.items():
        if digest(repo / name) != expected:
            raise ValueError(f'Damaged camera data shard: {name}')
    output.mkdir(exist_ok=True, parents=True)
    targets = [output / name for name in ('egoverse_final', 'egoverse_milestone')]
    if any(p.exists() for p in targets):
        raise FileExistsError('Select an empty --output directory or use --verify on an existing checkout.')
    with tempfile.TemporaryDirectory(dir=output) as temp_dir:
        temp = Path(temp_dir)
        with ZipFile(repo / 'cs230_source.zip') as archive:
            for member in archive.infolist():
                if not (temp / member.filename).resolve().is_relative_to(temp.resolve()):
                    raise ValueError(f'Unsafe archive name: {member.filename}')
            archive.extractall(temp)
        camera = temp / 'egoverse_final/data/vision'
        for split, pieces in [('train',4), ('val',1)]:
            images, labels = [], []
            for part in range(pieces):
                with np.load(repo / f'vision_{split}_{part}.npz', allow_pickle=False) as batch:
                    images.append(batch['rgb'])
                    labels.append(batch['xy_m'])
            np.savez_compressed(camera / f'{split}.npz', rgb=np.concatenate(images), xy_m=np.concatenate(labels))
        verify(temp)
        for target in targets:
            shutil.move(str(temp / target.name), target)


def verify(root):
    final = root / 'egoverse_final'
    learning = final / 'results/learning'
    protocol = json.loads((learning / 'data_protocol.json').read_text())
    deployment = json.loads((learning / 'deployment.json').read_text())
    vision = final / 'results/vision'
    selected = json.loads((vision / 'deployment_choice.json').read_text())
    if digest(learning / 'causal_dataset.npz') != protocol['causal_dataset_sha256']:
        raise ValueError('Human motion archive hash mismatch')
    if digest(final / deployment['checkpoint']) != deployment['sha256']:
        raise ValueError('Human model checkpoint hash mismatch')
    if digest(vision / selected['checkpoint']) != selected['sha256']:
        raise ValueError('Vision model checkpoint hash mismatch')
    for split, count in [('train', 1200), ('val', 240)]:
        with np.load(final / f'data/vision/{split}.npz', allow_pickle=False) as batch:
            if batch['rgb'].shape != (count,120,160,3) or batch['xy_m'].shape != (count,2):
                raise ValueError(f'Camera split has unexpected shape: {split}')
    print('Verified human data, deployed checkpoints, and 1,440 calibration images.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path.cwd())
    parser.add_argument('--verify', action='store_true', help='Check an already unpacked directory.')
    args = parser.parse_args()
    if args.verify:
        verify(args.output.resolve())
    else:
        unpack(Path(__file__).resolve().parent, args.output.resolve())
