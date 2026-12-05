"""Render independent, labeled camera calibration scenes in Isaac Sim 4.5.

The robot poses come from the original fixed-bin benchmark. Bin positions are
drawn independently of pose. This collection never reads final test scenes.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSET = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5/Isaac/Robots/Franka/franka.usd"

def collect(args):
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "width": 960, "height": 720, "renderer": "RayTracedLighting", "extra_args": ["--/app/vulkan=false", "--/renderer/multiGpu/enabled=false", "--/renderer/activeGpu=0"]})
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import FixedCuboid
    from isaacsim.robot.manipulators.examples.franka import Franka
    from isaacsim.sensors.camera import Camera
    from isaacsim.core.utils.types import ArticulationAction
    from pxr import UsdLux
    from scipy.spatial.transform import Rotation
    from PIL import Image
    started = time.perf_counter()
    world = World(stage_units_in_meters=1., physics_dt=1/240, rendering_dt=1/24)
    world.scene.add_default_ground_plane()
    arm = world.scene.add(Franka(prim_path="/World/Franka", name="franka", usd_path=ASSET))
    cube = world.scene.add(FixedCuboid(prim_path="/World/cube", name="cube", position=np.array([.5,-.2,.02]), size=.04, color=np.array([.95,.43,.12])))
    offsets = [(0,0,.005,.19,.19,.01),(0,.09,.03,.19,.01,.05),(0,-.09,.03,.19,.01,.05),(.09,0,.03,.01,.17,.05),(-.09,0,.03,.01,.17,.05)]
    pieces = []
    for i,(dx,dy,z,sx,sy,sz) in enumerate(offsets):
        pieces.append(world.scene.add(FixedCuboid(prim_path=f"/World/bin{i}",name=f"bin{i}",position=np.array([.5+dx,.15+dy,z]),size=1,scale=np.array([sx,sy,sz]),color=np.array([.12,.44,.64]))))
    UsdLux.DomeLight.Define(world.stage, "/World/light").CreateIntensityAttr(800.)
    eye = np.array([1.20,1.28,1.05])
    z = eye - [.32,0,.30]
    z /= np.linalg.norm(z)
    x = np.cross([0,0,1],z)
    x /= np.linalg.norm(x)
    rot = Rotation.from_matrix(np.column_stack((x,np.cross(z,x),z))).as_quat()
    cam = world.scene.add(Camera(prim_path="/World/camera",name="camera",position=eye,resolution=(960,720)))
    world.reset()
    cam.set_world_pose(position=eye,orientation=np.r_[rot[3],rot[:3]],camera_axes="usd")
    cam.set_focal_length(2.2)
    cam.initialize()
    for _ in range(12):
        world.step(render=True)
    poses = []
    trace_dir = args.milestone / "results/isaac_batch/learned/endpoint_bc_seed0"
    trace_files = sorted(trace_dir.glob("trial_*_states.csv"))
    assert len(trace_files) == 50
    for path in trace_files:
        with path.open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["phase"]=="transport policy"]
        poses.append(np.array([[float(r[f"q{i}"]) for i in range(9)]+[float(r[f"cube_{axis}"]) for axis in "xyz"] for r in rows]))
    dest=args.output
    dest.mkdir(parents=True,exist_ok=True)
    scenes=[]
    for partition, count, seed, ids in [("train",args.train,398001,range(40)),("val",args.val,398002,range(40,50))]:
        rng=np.random.default_rng(seed)
        images=[]
        xy=[]
        for i in range(count):
            center=rng.uniform([.23,.10],[.71,.345])
            trial=int(rng.choice(ids))
            k=int(rng.integers(10,len(poses[trial])-10))
            p=poses[trial][k]
            arm.set_joint_positions(p[:9]); arm.set_joint_velocities(np.zeros(9))
            if args.pose_steps:
                arm.get_articulation_controller().apply_action(ArticulationAction(joint_positions=p[:9]))
                for _ in range(args.pose_steps):
                    world.step(render=False)
            cube.set_world_pose(position=p[9:])
            for obj,(dx,dy,z,*_) in zip(pieces,offsets):
                obj.set_world_pose(position=np.array([center[0]+dx,center[1]+dy,z]))
            for _ in range(12):
                world.render()
            arr=cam.get_rgba()[:,:,:3].astype(np.uint8)
            thumb=Image.fromarray(arr).resize((160,120),Image.Resampling.LANCZOS)
            images.append(np.asarray(thumb));xy.append(center)
            row=dict(split=partition,index=i,x=center[0],y=center[1],pose_trial=trial,pose_row=k)
            if args.pose_steps:
                row['render_pose_max_joint_delta']=float(np.max(np.abs(p[:9]-arm.get_joint_positions())))
            scenes.append(row)
            if i in (0,1,2,3,4,5):
                Image.fromarray(arr).save(dest/f"{partition}_{i:04d}.jpg")
            if (i+1)%100==0:
                print(partition,i+1,"elapsed",time.perf_counter()-started,flush=True)
        np.savez_compressed(dest/f"{partition}.npz",rgb=np.stack(images),xy_m=np.stack(xy))
    (dest/"scenes.json").write_text(json.dumps(scenes))
    (dest/"collection.json").write_text(json.dumps(dict(train=args.train,validation=args.val,seconds=time.perf_counter()-started,bin_range=[[.23,.71],[.10,.345]],image_size=[160,120],renderer="Isaac Sim 4.5 RTX",independent_robot_pose_ids=True,render_updates_per_pose=12,physics_steps_to_propagate_pose=args.pose_steps),indent=2))
    app.close()

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--milestone",type=Path,default=ROOT.parent/"egoverse_milestone")
    parser.add_argument("--output",type=Path,default=ROOT/"data/vision")
    parser.add_argument("--train",type=int,default=1200)
    parser.add_argument("--val",type=int,default=240)
    parser.add_argument("--pose-steps",type=int,choices=[0,2],default=0,
                        help="Advance two controlled physics steps for the separate articulation diagnostic.")
    collect(parser.parse_args())
