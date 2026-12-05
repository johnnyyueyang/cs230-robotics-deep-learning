"""Compose real EgoVerse training excerpts and verified Isaac outcomes.

The edit uses explicitly labeled half-speed human examples, real-time robot
playback, direct cuts, and three short labels. It changes presentation only.
The manifest records source excerpts and the benchmark verification evidence.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FPS = 24
SIZE = (960, 720)


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def labeled(frame, text):
    canvas = Image.fromarray(frame).convert('RGBA')
    layer = Image.new('RGBA', SIZE)
    draw = ImageDraw.Draw(layer)
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 27)
    bounds = draw.textbbox((0, 0), text, font=font)
    width = bounds[2] - bounds[0]
    draw.rounded_rectangle((22, 22, 52 + width, 68), radius=9, fill=(10, 17, 23, 205))
    draw.text((37, 28), text, font=font, fill=(255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(canvas, layer).convert('RGB'))


def read_exact(stream, count):
    parts = []
    remaining = count
    while remaining:
        part = stream.read(remaining)
        if not part:
            break
        parts.append(part)
        remaining -= len(part)
    return b''.join(parts)


def build(config_path, output):
    config = json.loads(config_path.read_text(encoding='utf-8'))
    output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    clips = []
    position = 0
    with imageio.get_writer(str(output), fps=FPS, codec='libx264', quality=8,
                           macro_block_size=16,
                           ffmpeg_params=['-movflags', '+faststart']) as writer:
        for clip in config['clips']:
            source = ROOT / clip['source']
            args = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-ss', str(clip.get('start_s', 0))]
            if 'duration_s' in clip:
                args += ['-t', str(clip['duration_s'])]
            args += ['-i', str(source)]
            speed = float(clip.get('playback_speed', 1))
            if speed <= 0:
                raise ValueError('Playback speed must be positive')
            args += ['-an', '-vf', f'setpts=(PTS-STARTPTS)/{speed},scale=960:720:flags=lanczos,fps=24', '-f', 'rawvideo',
                     '-pix_fmt', 'rgb24', 'pipe:1']
            process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            count = 0
            last = None
            while True:
                data = read_exact(process.stdout, SIZE[0] * SIZE[1] * 3)
                if not data:
                    break
                if len(data) != SIZE[0] * SIZE[1] * 3:
                    raise RuntimeError('Incomplete decoded frame')
                frame = np.frombuffer(data, dtype=np.uint8).reshape(SIZE[1], SIZE[0], 3)
                last = labeled(frame, clip['label'])
                writer.append_data(last)
                count += 1
            errors = process.stderr.read().decode('utf-8', errors='replace')
            code = process.wait()
            if code or not count:
                raise RuntimeError(f'Decoding failed for {source}: {errors}')
            hold = round(clip.get('end_hold_s', 0) * FPS)
            for _ in range(hold):
                writer.append_data(last)
            clips.append({**clip, 'source_sha256': digest(source), 'output_start_frame': position,
                          'source_playback_frames': count, 'end_hold_frames': hold,
                          'output_start_s': position / FPS, 'output_end_s': (position + count + hold) / FPS})
            position += count + hold
    # Decode the entire final artifact, rather than trusting the container header.
    reader = imageio.get_reader(str(output))
    metadata = reader.get_meta_data()
    decoded_frames = sum(1 for _ in reader)
    reader.close()
    assert decoded_frames == position
    assert tuple(metadata['size']) == SIZE
    assert metadata['fps'] == FPS
    manifest = {
        'output': str(output.relative_to(ROOT)).replace('\\', '/'),
        'output_sha256': digest(output), 'resolution': list(SIZE), 'fps': FPS,
        'frames': decoded_frames, 'duration_s': position / FPS, 'audio': False,
        'captions': list(dict.fromkeys(c['label'] for c in clips)),
        'editing': 'Direct cuts; human excerpts explicitly labeled half-speed; robot motion at original speed; brief frozen final frames for robot outcomes.',
        'source_selection': config.get('source_selection', {}), 'clips': clips,
    }
    manifest_path = ROOT / 'results/video_showcase/edit_manifest.json'
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({'video': str(output), 'frames': decoded_frames, 'duration_s': position / FPS}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'results/video_showcase/edit_config.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'videos/egoverse_to_franka_showcase.mp4')
    args = parser.parse_args()
    build(args.config, args.output)
