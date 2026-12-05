"""Reproduce the pinned, licensed EgoVerse motion subset without private keys.

Run: python src/download_data.py [--previews]
Requires boto3, numpy, zarr. Uses only public read-only access documented by
the official EgoVerse project. Credentials stay in memory and are never printed.
The included manifests pin every original downloaded byte by SHA256.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import urllib.request

COMMIT = "9a4194b179836aab8653a1d922cdb24707e51cc5"
README_URL = f"https://raw.githubusercontent.com/GaTech-RL2/EgoVerse/{COMMIT}/README.md"
ROOT = Path(__file__).resolve().parents[1]


def public_readonly_client():
    import boto3
    with urllib.request.urlopen(README_URL, timeout=30) as response:
        readme = response.read().decode("utf8")
    key = re.search(r"AccessKeyId:\s*(\S+)", readme).group(1)
    secret = re.search(r"SecretAccessKey:\s*(\S+)", readme).group(1)
    sm = boto3.client("secretsmanager", region_name="us-east-2",
                      aws_access_key_id=key, aws_secret_access_key=secret)
    public = json.loads(sm.get_secret_value(
        SecretId="r2/rldb/public/credentials")["SecretString"])
    return boto3.client("s3", endpoint_url=public["endpoint_url"],
                        aws_access_key_id=public["access_key_id"],
                        aws_secret_access_key=public["secret_access_key"],
                        region_name="auto")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(data, previews=False, workers=8):
    client = public_readonly_client()
    manifest = json.loads((data / "download_manifest.json").read_text())
    if previews:
        manifest += json.loads((data / "human_previews/manifest.json").read_text())
        audit_manifest = data / "human_audit_previews/manifest.json"
        if audit_manifest.exists():
            manifest += json.loads(audit_manifest.read_text())

    def one(item):
        target = (data / item["path"]).resolve()
        if not target.is_relative_to(data.resolve()):
            raise ValueError("Manifest path is outside the data directory")
        if target.exists() and sha256(target) == item["sha256"]:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        uri = item["s3_uri"]
        if not uri.startswith("s3://rldb/"):
            raise ValueError("Unexpected source bucket")
        client.download_file("rldb", uri[len("s3://rldb/"):], str(target))
        if target.stat().st_size != item["bytes"] or sha256(target) != item["sha256"]:
            raise RuntimeError(f"Snapshot changed or corrupt download: {item['path']}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, manifest))
    print(f"Verified {len(manifest)} original files against the snapshot manifest.")


def export_npz(data):
    import numpy as np
    import zarr
    episodes = json.loads((data / "source_episodes.json").read_text())
    output = data / "episodes"
    output.mkdir(exist_ok=True)
    for ep in episodes:
        g = zarr.open_group(str(data / "raw_motion" / (ep["episode_hash"] + ".zarr")), mode="r")
        n = g.attrs["total_frames"]  # Source storage is padded; never use array.shape[0].
        ee = np.asarray(g["right.obs_ee_pose"][:n])
        kp = np.asarray(g["right.obs_keypoints"][:n]).reshape(n, 21, 3)
        raw = np.asarray(g["right.obs_aria_keypoints"][:n]).reshape(n, 21, 3)
        np.savez_compressed(output / (ep["episode_hash"] + ".npz"),
            pos=ee[:, :3], quat=ee[:, 3:], keypoints=kp,
            timestamps=np.asarray(g["obs_rgb_timestamps_ns"][:n]),
            head=np.asarray(g["obs_head_pose"][:n]),
            wrist=np.asarray(g["right.obs_wrist_pose"][:n]),
            pinch=np.linalg.norm(kp[:, 4] - kp[:, 8], axis=-1),
            raw_pinch=np.linalg.norm(raw[:, 0] - raw[:, 1], axis=-1),
            aria_keypoints=raw)
    print(f"Exported {len(episodes)} unpadded NPZ recordings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--previews", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-export", action="store_true")
    args = parser.parse_args()
    download(args.data_dir, args.previews, args.workers)
    if not args.skip_export:
        export_npz(args.data_dir)
