"""Fit camera goal estimators on independent Isaac calibration scenes.

Fit and freeze on calibration splits before running the separate evaluation
command on images of the new physical benchmark. Distances are in meters.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/vision"
DATA = ROOT / "data/vision"


class PixelLocator(nn.Module):
    """A local image detector followed by spatial softmax and coordinate regression."""
    def __init__(self):
        super().__init__()
        self.detector = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.ReLU(), nn.Conv2d(24, 1, 1))
        self.reader = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 2))
        y, x = torch.meshgrid(torch.linspace(-1, 1, 30), torch.linspace(-1, 1, 40), indexing="ij")
        self.register_buffer("coordinates", torch.stack([x, y, x*x, x*y, y*y]).flatten(1))
        self.register_buffer("origin", torch.tensor([.47, .22]))
        self.register_buffer("scale", torch.tensor([.20, .12]))

    def forward(self, x):
        score = self.detector(x).flatten(1)
        probability = torch.softmax(score, dim=1)
        moments = probability @ self.coordinates.T
        return self.origin + self.scale * self.reader(moments)


def color_features(images):
    """Largest connected cyan component. Quadratic calibration maps centroid to XY."""
    features = []
    for image in images:
        r, g, b = np.moveaxis(image.astype(float), -1, 0)
        mask = (g-r > 64) & (b-r > 75) & (b-g < 48)
        component, count = label(mask)
        if count:
            sizes = np.bincount(component.ravel())
            y, x = np.nonzero(component == (np.argmax(sizes[1:]) + 1))
            u, v = x.mean()/image.shape[1], y.mean()/image.shape[0]
        else:
            u, v = .5, .75
        features.append([1, u, v, u*u, u*v, v*v])
    return np.asarray(features)


def tensor(images, device):
    return torch.as_tensor(images,device=device).permute(0,3,1,2).float().div_(255)


def metric(pred, truth):
    errors = np.linalg.norm(pred - truth, axis=1) * 1000
    return dict(mean_mm=float(errors.mean()), median_mm=float(np.median(errors)),
                p90_mm=float(np.percentile(errors,90)), max_mm=float(errors.max()))


@torch.no_grad()
def predict(model, array, device):
    model.eval()
    return np.concatenate([model(tensor(a,device)).cpu().numpy() for a in np.array_split(array,max(1,(len(array)+63)//64))])


def fit(args):
    OUT.mkdir(exist_ok=True,parents=True)
    train, val = [np.load(DATA/f"{s}.npz") for s in ("train","val")]
    images, xy = train["rgb"], train["xy_m"].astype(np.float32)
    val_images, val_xy = val["rgb"], val["xy_m"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(3)
    # Keep compressed native inputs on the host. Only batches enter the GPU.
    features = color_features(images)
    weights = np.linalg.lstsq(features,xy,rcond=None)[0]
    np.savez(OUT/"color_baseline.npz",weights=weights,mean=xy.mean(0))
    validation = {"mean":metric(xy.mean(0),val_xy),"color":metric(color_features(val_images)@weights,val_xy)}
    histories = []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = PixelLocator().to(device)
        optimizer = torch.optim.Adam(model.parameters(),lr=.002)
        start = time.perf_counter()
        best = float("inf")
        for epoch in range(1,args.epochs+1):
            if epoch == args.epochs * 2 // 3:
                for group in optimizer.param_groups:
                    group["lr"] *= .25
            model.train()
            losses = []
            for indices in np.array_split(rng.permutation(len(xy)),(len(xy)+31)//32):
                x = tensor(images[indices],device)
                # Per-image illumination changes preserve the physical target.
                gains = torch.empty(len(x),3,1,1,device=device).uniform_(.92,1.08)
                x = torch.clamp(x*gains,0,1)
                y = torch.as_tensor(xy[indices],device=device)
                diff = model(x) - y
                loss = (diff/model.scale).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            val_score = metric(predict(model,val_images,device),val_xy)
            histories.append(dict(seed=seed,epoch=epoch,train_loss=np.mean(losses),validation_mm=val_score["mean_mm"]))
            if val_score["mean_mm"] < best:
                best=val_score["mean_mm"]
                torch.save(dict(state=model.state_dict(),seed=seed,epoch=epoch),OUT/f"locator_seed{seed}.pt")
            if epoch in [1,5,10,20,40,args.epochs]:
                print(seed,epoch,val_score["mean_mm"],flush=True)
        model.load_state_dict(torch.load(OUT/f"locator_seed{seed}.pt",map_location=device)["state"])
        validation[f"cnn_{seed}"]=dict(**metric(predict(model,val_images,device),val_xy),seconds=time.perf_counter()-start,
                parameters=sum(p.numel() for p in model.parameters()),training=metric(predict(model,images,device),xy))
    # Prediction for the robot always uses seed zero, fixed before opening test results.
    result=dict(training_examples=len(xy),validation_examples=len(val_xy),selection="minimum validation mean Euclidean error per seed; seed 0 for execution",validation=validation)
    (OUT/"validation.json").write_text(json.dumps(result,indent=2))
    (OUT/"history.json").write_text(json.dumps(histories,indent=2))


def evaluate(args):
    device = torch.device("cpu")
    torch.set_num_threads(3)
    files=sorted(args.images.glob("trial_*_postshift.png"))
    if not files:
        raise ValueError(f"No RGB test frames in {args.images}")
    ids=[int(f.name.split("_")[1]) for f in files]
    images=np.stack([np.asarray(Image.open(f).convert("RGB").resize((160,120),Image.Resampling.LANCZOS)) for f in files])
    params=np.load(OUT/"color_baseline.npz")
    preds={"color":color_features(images) @ params["weights"],"mean":np.tile(params["mean"],(len(images),1))}
    for path in sorted(OUT.glob("locator_seed*.pt")):
        packet=torch.load(path,map_location=device)
        model=PixelLocator()
        model.load_state_dict(packet["state"])
        preds[f"cnn_{packet['seed']}"]=predict(model,images,device)
    records={str(i):{k:v[j].tolist() for k,v in preds.items()} for j,i in enumerate(ids)}
    (OUT/"benchmark_predictions.json").write_text(json.dumps(records,indent=2))
    print("Predicted",len(records),"scenes, including seed 0 for execution.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["fit","evaluate"])
    p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2])
    p.add_argument("--epochs",type=int,default=60)
    p.add_argument("--images",type=Path,default=ROOT/"results/sim/test/smooth_correction")
    args=p.parse_args()
    fit(args) if args.action=="fit" else evaluate(args)
