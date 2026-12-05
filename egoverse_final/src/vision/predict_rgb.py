"""Estimate one bin center from a camera image with the frozen heatmap network."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from learn_heatmap import Heatmap, predict


def locate(image, checkpoint):
    torch.set_num_threads(2)
    started = time.perf_counter()
    model = Heatmap()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state"])
    model.eval()
    with Image.open(image) as source:
        rgb = np.array(source.convert("RGB").resize((160, 120), Image.Resampling.LANCZOS))
    xy = predict(model, rgb[None, ...], "cpu")[0]
    return {
        "predicted_goal_xy": xy.tolist(),
        "unit": "m",
        "elapsed_seconds_after_import": time.perf_counter() - started,
        "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(locate(args.image, args.checkpoint), indent=2))
