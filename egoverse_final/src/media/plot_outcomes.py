"""Pair actual final replay frames without changing the simulated scene."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--success-frame',type=Path,required=True)
    p.add_argument('--failure-frame',type=Path,required=True)
    a=p.parse_args()
    images=[Image.open(path).convert('RGB') for path in [a.success_frame,a.failure_frame]]
    width,height=images[0].size
    assert all(im.size==(width,height) for im in images)
    panel=Image.new('RGB',(2*width+12,height+50),'white')
    font_path=Path('C:/Windows/Fonts/segoeui.ttf')
    font=ImageFont.truetype(str(font_path),28) if font_path.exists() else ImageFont.load_default(size=28)
    draw=ImageDraw.Draw(panel)
    for i,(im,label) in enumerate(zip(images,['Scene 0: successful placement','Scene 1: failed lift'])):
        panel.paste(im,(i*(width+12),50))
        draw.text((i*(width+12)+12,6),label,fill='#182f46',font=font)
    out=ROOT/'report/figures/fresh_robot_execution.jpg'
    panel.save(out,quality=95)
    proof=ROOT/'results/figures/fresh_robot_execution_provenance.json'
    proof.parent.mkdir(parents=True,exist_ok=True)
    proof.write_text(json.dumps({'source_frames':[{ 'path':str(x.relative_to(ROOT)),
        'sha256':hashlib.sha256(x.read_bytes()).hexdigest()} for x in [a.success_frame.resolve(),a.failure_frame.resolve()]],
        'editing':'Unmodified simulation views paired with labels outside the images; no scene content edited.',
        'same_deployed_model':True},indent=2))
    print(out)


if __name__=='__main__':main()
