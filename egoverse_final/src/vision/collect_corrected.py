"""Collect articulated calibration images, with propagated joint poses and audited labels.

The first 1200/240 bin/pose draws match the archived static-pose dataset. All
rendered objects match the camera scene geometry. Bin/cube are visual-only in
this calibration collector so their prior sampled positions cannot collide with
the arm during the two physics steps needed to propagate articulation state.
This collector is not a robot task evaluation; held objects are placed from
recorded motion traces. The separate benchmark uses genuine contact dynamics.
"""
import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
ASSET='https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5/Isaac/Robots/Franka/franka.usd'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'data/vision_corrected')
    p.add_argument('--milestone',type=Path,default=ROOT.parent/'egoverse_milestone')
    p.add_argument('--train',type=int,default=4800)
    p.add_argument('--val',type=int,default=960)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    began=time.perf_counter()
    os.environ['OMNI_KIT_ACCEPT_EULA']='YES'
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'width':960,'height':720,'renderer':'RayTracedLighting','extra_args':['--/app/vulkan=false','--/renderer/multiGpu/enabled=false','--/renderer/activeGpu=0']})
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import VisualCuboid
    from isaacsim.robot.manipulators.examples.franka import Franka
    from isaacsim.sensors.camera import Camera
    from isaacsim.core.utils.types import ArticulationAction
    from pxr import UsdLux
    from scipy.spatial.transform import Rotation
    from PIL import Image
    world=World(stage_units_in_meters=1.,physics_dt=1/240,rendering_dt=1/24)
    world.scene.add_default_ground_plane()
    arm=world.scene.add(Franka(prim_path='/World/Franka',name='franka',usd_path=ASSET))
    cube=world.scene.add(VisualCuboid(prim_path='/World/cube',name='cube',position=np.array([.5,-.2,.02]),size=.04,color=np.array([.95,.43,.12])))
    offsets=[(0,0,.005,.19,.19,.01),(0,.09,.03,.19,.01,.05),(0,-.09,.03,.19,.01,.05),(.09,0,.03,.01,.17,.05),(-.09,0,.03,.01,.17,.05)]
    pieces=[]
    for i,(dx,dy,z,sx,sy,sz) in enumerate(offsets):
        pieces.append(world.scene.add(VisualCuboid(prim_path=f'/World/bin{i}',name=f'bin{i}',position=np.array([.5+dx,.15+dy,z]),size=1.,scale=np.array([sx,sy,sz]),color=np.array([.12,.44,.64]))))
    UsdLux.DomeLight.Define(world.stage,'/World/light').CreateIntensityAttr(800.)
    eye=np.array([1.20,1.28,1.05]); z=eye-[.32,0,.30]; z/=np.linalg.norm(z)
    x=np.cross([0,0,1],z);x/=np.linalg.norm(x)
    rot=Rotation.from_matrix(np.column_stack((x,np.cross(z,x),z))).as_quat()
    cam=world.scene.add(Camera(prim_path='/World/camera',name='camera',position=eye,resolution=(960,720)))
    world.reset()
    cam.set_world_pose(position=eye,orientation=np.r_[rot[3],rot[:3]],camera_axes='usd')
    cam.set_focal_length(2.2);cam.initialize()
    arm.get_articulation_controller().set_gains(kps=np.array([4500,4500,3500,3500,2000,2000,2000,5000,5000]),kds=np.array([450,450,350,350,200,200,200,100,100]))
    for _ in range(12):world.step(render=False)
    for _ in range(12):world.render()
    calibration={'intrinsics':cam.get_intrinsics_matrix().tolist(),'eye_xyz':eye.tolist(),'quaternion_wxyz':np.r_[rot[3],rot[:3]].tolist(),'resolution':[960,720],'focal_length':cam.get_focal_length()}
    (args.output/'calibration.json').write_text(json.dumps(calibration,indent=2))
    trace_dir=args.milestone/'results/isaac_batch/learned/endpoint_bc_seed0'
    traces=sorted(trace_dir.glob('trial_*_states.csv'));assert len(traces)==50
    poses=[];source_hashes={}
    for path in traces:
        rows=[r for r in csv.DictReader(path.open()) if r['phase']=='transport policy']
        poses.append(np.array([[float(r[f'q{i}']) for i in range(9)]+[float(r[f'cube_{axis}']) for axis in 'xyz']+[float(r[f'tcp_{axis}']) for axis in 'xyz'] for r in rows]))
        source_hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    scenes=[];statistics={};max_render_delta=0.;max_q_error=0.
    for partition,count,seed,ids in [('train',args.train,398001,range(40)),('val',args.val,398002,range(40,50))]:
        rng=np.random.default_rng(seed);images=[];labels=[];requested=[];actual=[];cube_positions=[];pose_ids=[];pose_rows=[]
        for i in range(count):
            center=rng.uniform([.23,.10],[.71,.345]);trial=int(rng.choice(ids));k=int(rng.integers(10,len(poses[trial])-10));pose=poses[trial][k]
            arm.set_joint_positions(pose[:9]);arm.set_joint_velocities(np.zeros(9))
            arm.get_articulation_controller().apply_action(ArticulationAction(joint_positions=pose[:9]))
            for _ in range(2):world.step(render=False)
            realized=arm.get_joint_positions().copy();q_error=float(np.max(np.abs(realized-pose[:9])))
            max_q_error=max(max_q_error,q_error)
            if q_error>.05:raise RuntimeError(f'Pose failed to hold: {partition} {i} max joint error {q_error}')
            cube.set_world_pose(position=pose[9:12],orientation=np.array([1.,0.,0.,0.]))
            for obj,(dx,dy,z,*_) in zip(pieces,offsets):obj.set_world_pose(position=np.array([center[0]+dx,center[1]+dy,z]))
            for _ in range(12):
                before=float(world.current_time);world.render();delta=float(world.current_time)-before
                max_render_delta=max(max_render_delta,abs(delta));assert delta==0.
            rgba=cam.get_rgba();assert rgba is not None and rgba.size
            arr=rgba[:,:,:3].astype(np.uint8);thumb=np.asarray(Image.fromarray(arr).resize((160,120),Image.Resampling.LANCZOS))
            images.append(thumb);labels.append(center);requested.append(pose[:9]);actual.append(realized);cube_positions.append(pose[9:12]);pose_ids.append(trial);pose_rows.append(k)
            scenes.append({'split':partition,'index':i,'x':float(center[0]),'y':float(center[1]),'pose_trial':trial,'pose_row':k,'render_pose_max_joint_delta':q_error,'requested_joint_positions':pose[:9].tolist(),'actual_joint_positions':realized.tolist(),'cube_xyz':pose[9:12].tolist(),'source_tcp_xyz':pose[12:15].tolist(),'physics_steps':2,'render_only_steps':12})
            if i<12:Image.fromarray(arr).save(args.output/f'{partition}_{i:04d}.jpg',quality=95)
            if (i+1)%200==0:print(partition,i+1,'seconds',time.perf_counter()-began,'max_q_delta',max_q_error,flush=True)
        rgb=np.stack(images);xy=np.stack(labels)
        np.savez_compressed(args.output/f'{partition}.npz',rgb=rgb,xy_m=xy,requested_q=np.stack(requested),actual_q=np.stack(actual),cube_xyz=np.stack(cube_positions),pose_trial=np.array(pose_ids),pose_row=np.array(pose_rows))
        crop=rgb[:,12:55,60:116].astype(np.float32)
        statistics[partition]={'count':count,'seed':seed,'pose_trial_ids':sorted(set(pose_ids)),'unique_pose_pairs':len(set(zip(pose_ids,pose_rows))),'mean_upper_arm_pixel_std':float(crop.std(0).mean()),'max_joint_delta':float(np.max(np.abs(np.stack(requested)-np.stack(actual)))),'requested_joint_std':np.std(requested,0).tolist(),'actual_joint_std':np.std(actual,0).tolist()}
        (args.output/'scenes.json').write_text(json.dumps(scenes))
        (args.output/'progress.json').write_text(json.dumps(statistics,indent=2))
        print('PARTITION_COMPLETE',partition,time.perf_counter()-began,flush=True)
    assert not set(statistics['train']['pose_trial_ids']) & set(statistics['val']['pose_trial_ids'])
    for split in statistics:assert statistics[split]['mean_upper_arm_pixel_std']>5.,'Rendered arm does not vary'
    report={'train':args.train,'validation':args.val,'seconds_including_startup':time.perf_counter()-began,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'partitions':statistics,'bin_range':[[.23,.71],[.10,.345]],'image_size':[160,120],'renderer':'Isaac Sim4.5 RTX D3D12','physics_steps_to_propagate_pose':2,'render_updates_per_pose':12,'max_render_physics_time_delta':max_render_delta,'max_requested_vs_actual_joint_delta':max_q_error,'original_draw_schedule_matches':True,'calibration_objects_visual_only':True,'cube_orientation':'Identity; source traces record position but not cube orientation. Cube is symmetric; no orientation-transfer claim.','source_trace_sha256':source_hashes,'test_data_read':False}
    (args.output/'collection.json').write_text(json.dumps(report,indent=2))
    print('COLLECTION_COMPLETE',report['seconds_including_startup'],flush=True);app.close()


if __name__=='__main__':main()
