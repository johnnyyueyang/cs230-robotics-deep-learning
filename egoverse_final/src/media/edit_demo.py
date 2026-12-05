from pathlib import Path
import json
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
import argparse
from hashlib import sha256

ROOT=Path(__file__).resolve().parents[2]
MILESTONE=ROOT.parent/"egoverse_milestone"

def make(args):
    # Take both clips from the same prespecified scene so the task geometry is comparable.
    manifest=json.loads((MILESTONE/"results/video_showcase/edit_manifest.json").read_text())
    source=MILESTONE/manifest["output"]
    cliplist=[(source,0,148,None,"EgoVerse  ½×")]
    cliplist.extend((f,0,None,18,label) for f,label in [(args.recovery,"Success"),(args.failure,"Failure")])
    font=ImageFont.load_default(size=27)
    for font_file in ("C:/Windows/Fonts/segoeui.ttf","/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(font_file).exists():
            font=ImageFont.truetype(font_file,27)
            break
    total=0
    provenance=[]
    with imageio.get_writer(str(args.output),fps=24,codec="libx264",quality=8,macro_block_size=16,ffmpeg_params=["-movflags","+faststart","-metadata","comment=Human footage: EgoVerse consortium, CC BY-SA 4.0. Excerpts and playback edits. See accompanying CREDITS.txt."]) as writer:
        for path,first,stop,hold,caption in cliplist:
            reader=imageio.get_reader(path)
            frames_written=0
            for index,data in enumerate(reader):
                if stop is not None and index>=stop:break
                if index<first:continue
                im=Image.fromarray(data)
                if path != source:
                    im=im.convert("RGBA")
                    label=Image.new("RGBA",im.size)
                    dr=ImageDraw.Draw(label)
                    dr.rounded_rectangle((22,22,54+dr.textlength(caption,font=font),69),radius=9,fill=(12,18,24,195))
                    dr.text((37,27),caption,font=font,fill="white")
                    im=Image.alpha_composite(im,label).convert("RGB")
                last=np.asarray(im)
                writer.append_data(last);frames_written+=1
            reader.close()
            for _ in range(hold or 0):writer.append_data(last)
            provenance.append(dict(file=path.name,sha256=sha256(path.read_bytes()).hexdigest(),start=total,frames=frames_written,hold=hold or 0,caption=caption if path!=source else manifest["captions"][0]))
            total+=frames_written+(hold or 0)
    reader=imageio.get_reader(args.output);count=sum(1 for _ in reader);reader.close()
    assert total==count
    (args.output.parent/"video_edit.json").write_text(json.dumps(dict(fps=24,frames=total,duration_seconds=total/24,clips=provenance),indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--recovery",type=Path,required=True)
    p.add_argument("--failure",type=Path,required=True)
    p.add_argument("--output",type=Path,default=ROOT/"media/final_demo.mp4")
    make(p.parse_args())
