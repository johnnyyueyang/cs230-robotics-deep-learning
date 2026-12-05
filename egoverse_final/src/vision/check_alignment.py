"""Verify camera pose labels by comparing current and lagged projected positions."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from learn_goal import color_features
from learn_heatmap import project
p=argparse.ArgumentParser()
p.add_argument("folder",type=Path); p.add_argument("--out",type=Path,required=True)
a=p.parse_args()
results={}
for split in ["train","val"]:
    pack=np.load(a.folder/f"{split}.npz")
    px=project(pack["xy_m"])
    obs=color_features(pack["rgb"])[:,1:3]*[160,120]
    per_lag={}
    for lag in (0,1,2):
        dist=np.linalg.norm(obs[2:]-px[2-lag:len(px)-lag],axis=1)
        per_lag[lag]=float(np.median(dist))
    results[split]=per_lag
    sheet=Image.new("RGB",(800,240))
    for j in range(10):
        im=Image.fromarray(pack["rgb"][j])
        u,v=px[j]; ImageDraw.Draw(im).ellipse((u-3,v-3,u+3,v+3),outline="red",width=1)
        sheet.paste(im,(j%5*160,j//5*120))
    a.out.mkdir(parents=True,exist_ok=True)
    sheet.save(a.out/f"{split}_camera_audit.png")
print(json.dumps(results,indent=2))
(a.out/"camera_alignment.json").write_text(json.dumps(results,indent=2))
