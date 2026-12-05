"""Train a bin detector with calibrated heatmap supervision and local subpixel readout."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn
from PIL import Image
from learn_goal import ROOT, OUT, DATA, metric, tensor

# Nominal external camera. No held-out image is used for calibration.
EYE = np.array([1.20,1.28,1.05])
VIEW = EYE - np.array([.32,0,.30]); VIEW /= np.linalg.norm(VIEW)
RIGHT = np.cross([0,0,1],VIEW); RIGHT /= np.linalg.norm(RIGHT)
UP = np.cross(VIEW,RIGHT)
F = 1007.8740234375 / 6
Z = .03

def project(xy):
    delta=np.c_[xy,np.full(len(xy),Z)]-EYE
    depth=delta @ (-VIEW)
    return np.column_stack([80+F*(delta@RIGHT)/depth,60-F*(delta@UP)/depth])

def unproject(uv):
    ray = (uv[:,0:1]-80)/F*RIGHT - (uv[:,1:2]-60)/F*UP - VIEW
    return (EYE + ray*((Z-EYE[2])/ray[:,2:3]))[:,:2]

class Heatmap(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(3,16,5,2,2),nn.ReLU(),
            nn.Conv2d(16,24,3,2,1),nn.ReLU(),
            nn.Conv2d(24,32,3,padding=1),nn.ReLU(),
            nn.Conv2d(32,32,3,padding=2,dilation=2),nn.ReLU(),
            nn.Conv2d(32,24,3,padding=4,dilation=4),nn.ReLU(),nn.Conv2d(24,1,1))
        y,x = torch.meshgrid(torch.arange(30)*4.,torch.arange(40)*4.,indexing="ij")
        self.register_buffer("coords",torch.stack([x,y],dim=-1).reshape(-1,2))
    def forward(self,x):
        return self.layers(x).flatten(1)

@torch.no_grad()
def predict(model,imgs,device):
    pixels=[]
    for b in np.array_split(imgs, max(1,(len(imgs)+63)//64)):
        probs=model(tensor(b,device)).softmax(1)
        pixels.append((probs @ model.coords).cpu().numpy())
    return unproject(np.concatenate(pixels))

def fit(args):
    rngbase=args.seed
    va=np.load(DATA/"val.npz");tr=np.load(DATA/"train.npz")
    x=tr["rgb"]; y=tr["xy_m"]; uv=project(y)
    print("geometric roundtrip max m",np.abs(unproject(uv)-y).max(),flush=True)
    device="cuda" if torch.cuda.is_available() else "cpu"
    history=[]
    for seed in rngbase:
        rng=np.random.default_rng(seed);torch.manual_seed(seed)
        model=Heatmap().to(device)
        opt=torch.optim.Adam(model.parameters(),lr=.001)
        start=time.perf_counter();best=1e9
        for ep in range(1,args.epochs+1):
            if ep==args.epochs*2//3:
                for g in opt.param_groups:g["lr"]*=.25
            for ids in np.array_split(rng.permutation(len(x)),(len(x)+31)//32):
                rgb=tensor(x[ids],device)
                rgb=(rgb*torch.empty((len(ids),3,1,1),device=device).uniform_(.95,1.05)).clamp(0,1)
                target=torch.tensor(uv[ids],dtype=torch.float32,device=device)
                sq=(model.coords[None]-target[:,None]).square().sum(-1)
                label=(-sq/(2*3.0**2)).softmax(1)
                score=model(rgb)
                loss=-(label*score.log_softmax(1)).sum(1).mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            pred=predict(model,va["rgb"],device)
            validation=metric(pred,va["xy_m"])["mean_mm"]
            history.append({"seed":seed,"epoch":ep,"validation_mm":validation})
            if validation<best:
                best=validation;torch.save({"state":model.state_dict(),"seed":seed,"epoch":ep},OUT/f"heatmap_seed{seed}.pt")
            if ep in (1,5,10,20,40): print(seed,ep,validation,flush=True)
        data=torch.load(OUT/f"heatmap_seed{seed}.pt",map_location=device)
        model.load_state_dict(data["state"])
        (OUT/f"heatmap_validation_seed{seed}.json").write_text(json.dumps(dict(seed=seed,epoch=data["epoch"],validation=metric(predict(model,va["rgb"],device),va["xy_m"]),training=metric(predict(model,x,device),y),seconds=time.perf_counter()-start,parameters=sum(p.numel() for p in model.parameters())),indent=2))
    (OUT/"heatmap_history.json").write_text(json.dumps(history,indent=2))
def evaluate(folder):
    files=sorted(folder.glob("trial_*_postshift.png"));ids=[int(f.name.split("_")[1]) for f in files]
    assert len(set(ids))==60
    imgs=np.stack([np.array(Image.open(f).convert("RGB").resize((160,120),Image.Resampling.LANCZOS)) for f in files])
    records=json.loads((OUT/"benchmark_predictions.json").read_text())
    for path in sorted(OUT.glob("heatmap_seed*.pt")):
        cp=torch.load(path,map_location="cpu");model=Heatmap()
        model.load_state_dict(cp["state"]);p=predict(model,imgs,"cpu")
        for i,xy in zip(ids,p):records[str(i)][f"heatmap_{cp['seed']}"]=xy.tolist()
    (OUT/"benchmark_predictions.json").write_text(json.dumps(records,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["fit","evaluate"])
    p.add_argument("--seed",type=int,nargs="+",default=[0,1,2]);p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--images",type=Path,default=ROOT/"results/sim/test/smooth_correction")
    args=p.parse_args()
    if args.action=="fit":fit(args)
    else:evaluate(args.images)
