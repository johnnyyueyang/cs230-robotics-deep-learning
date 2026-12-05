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
    for name, expected in checksums['shards'].items():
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
            archive_path = camera / f'{split}.npz'
            with archive_path.open('wb') as output_file:
                for part in range(pieces):
                    with (repo / f'vision_{split}.{part:03d}').open('rb') as shard:
                        shutil.copyfileobj(shard,output_file)
            if digest(archive_path) != checksums['archives'][split]:
                raise ValueError(f'Camera archive hash does not match original for {split}')
        for entry in checksums.get('additional_archives', []):
            archive_path = temp / entry['path']
            if not archive_path.resolve().is_relative_to(temp.resolve()):
                raise ValueError('Unsafe camera archive path')
            archive_path.parent.mkdir(parents=True, exist_ok=True)
            with archive_path.open('wb') as output_file:
                for name in entry['shards']:
                    with (repo / name).open('rb') as shard:
                        shutil.copyfileobj(shard, output_file)
            if digest(archive_path) != entry['sha256']:
                raise ValueError(f'Camera archive hash mismatch: {entry["path"]}')
        # Large post-move PNGs are browsable files in the Git tree and are kept
        # outside the smaller source archive. Copy and check every one before
        # publishing an extracted evaluation checkout.
        image_manifest = temp / 'egoverse_final/results/appearance/test_manifest.json'
        if image_manifest.exists():
            data = json.loads(image_manifest.read_text())['image_paths_and_hashes']
            for name, expected_hash in data.items():
                relative = Path('egoverse_final') / name.replace('\\', '/')
                test_archive=repo/f'camera_test_{int(relative.name.split("_")[1])//30}.zip'
                source = repo / relative
                if not source.is_file():
                    source = repo / 'camera_test' / relative.name
                target = temp / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if source.is_file():
                    shutil.copyfile(source, target)
                elif test_archive.exists():
                    with ZipFile(test_archive) as archive:
                        target.write_bytes(archive.read(relative.name))
                else:
                    raise FileNotFoundError(f'Missing held-out camera image {relative.name} and {test_archive.name}')
                if digest(target) != expected_hash:
                    raise ValueError(f'Held-out camera input hash differs: {relative.name}')
        fresh_manifest = repo / 'corrected_image_manifest.json'
        if fresh_manifest.is_file():
            for entry in json.loads(fresh_manifest.read_text()):
                target = temp / entry['path']
                if not target.resolve().is_relative_to(temp.resolve()):
                    raise ValueError('Unsafe corrected image path')
                target.parent.mkdir(parents=True,exist_ok=True)
                with ZipFile(repo/entry['archive']) as archive:
                    target.write_bytes(archive.read(entry['path']))
                if digest(target) != entry['sha256']:
                    raise ValueError(f'Corrected test image hash mismatch: {entry["path"]}')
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
    if digest(final / deployment['checkpoint'].replace('\\', '/')) != deployment['sha256']:
        raise ValueError('Human model checkpoint hash mismatch')
    if digest(vision / selected['checkpoint']) != selected['sha256']:
        raise ValueError('Vision model checkpoint hash mismatch')
    for split, count in [('train', 1200), ('val', 240)]:
        with np.load(final / f'data/vision/{split}.npz', allow_pickle=False) as batch:
            if batch['rgb'].shape != (count,120,160,3) or batch['xy_m'].shape != (count,2):
                raise ValueError(f'Camera split has unexpected shape: {split}')
    corrected_count = 0
    for split, count in [('train', 4800), ('val', 960)]:
        path = final / f'data/vision_corrected/{split}.npz'
        if path.is_file():
            with np.load(path, allow_pickle=False) as batch:
                if batch['rgb'].shape != (count,120,160,3) or batch['xy_m'].shape != (count,2):
                    raise ValueError(f'Corrected camera split has unexpected shape: {split}')
            corrected_count += count
    print(f'Verified human data, deployed checkpoints, 1,440 original and {corrected_count:,} corrected calibration images.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path.cwd())
    parser.add_argument('--verify', action='store_true', help='Check an already unpacked directory.')
    args = parser.parse_args()
    if args.verify:
        verify(args.output.resolve())
    else:
        unpack(Path(__file__).resolve().parent, args.output.resolve())
