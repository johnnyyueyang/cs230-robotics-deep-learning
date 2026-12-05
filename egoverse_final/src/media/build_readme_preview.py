"""Create a looping README preview of the complete, verified demonstration."""
import hashlib
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def main():
    source = ROOT / 'media/final_demo.mp4'
    target = ROOT / 'media/readme_demo.gif'
    filters = (
        'fps=10,scale=480:-1:flags=lanczos,split[a][b];'
        '[a]palettegen=max_colors=128:stats_mode=diff[p];'
        '[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle'
    )
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
        '-y', '-i', str(source), '-filter_complex', filters, '-loop', '0',
        str(target),
    ], check=True)
    with Image.open(target) as preview:
        assert preview.info.get('loop') == 0
        size = preview.size
        frames = preview.n_frames
        duration = 0
        for index in range(frames):
            preview.seek(index)
            preview.load()
            duration += preview.info['duration']
    assert frames == 285 and abs(duration / 1000 - 28.5) < 0.05
    assert target.stat().st_size < 10_000_000
    manifest = {
        'source': source.name,
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'preview': target.name,
        'preview_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
        'bytes': target.stat().st_size,
        'resolution': size,
        'frames': frames,
        'duration_seconds': duration / 1000,
        'loop': 'infinite',
        'adaptation': 'Full original sequence and timing preserved; downsampled to 480px width and 10 frames per second, with GIF palette quantization. No added captions or scene edits.',
        'credits': 'CREDITS.txt',
    }
    (target.parent / 'readme_preview.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
