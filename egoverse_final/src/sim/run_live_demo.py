"""Separate live RGB-inference integration demo, never added to benchmark counts.

This is separate from the 400-trial PyBullet benchmark. Only transport is learned;
approach, grasp, release, IK and state-based control are scripted. No object weld,
attachment is used; scene state is reset only between episodes.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import importlib.util
from controllers_final import METHODS,interpolate,replan

BASE=Path(__file__).resolve().parents[2]
DT=1/240
ASSET='https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5/Isaac/Robots/Franka/franka.usd'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=['development','test'],default='development')
    parser.add_argument('--trials',nargs='+',type=int,default=[0])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--video',action='store_true')
    parser.add_argument('--capture-shift',action='store_true')
    parser.add_argument('--methods',nargs='+',choices=['vision_smooth','vision_prefix'],default=['vision_prefix'])
    parser.add_argument('--prefix-module',type=Path)
    parser.add_argument('--prefix-checkpoint',type=Path)
    parser.add_argument('--vision-predictions',type=Path)
    parser.add_argument('--vision-checkpoint',type=Path,required=True)
    parser.add_argument('--vision-helper',type=Path,default=BASE/'src/vision/predict_rgb.py')
    parser.add_argument('--fit-python',type=Path,default=BASE.parents[1]/'work/venv/Scripts/python.exe')
    args=parser.parse_args()
    args.method=args.methods[0]
    inp_path=BASE/'results/sim/inputs'/f'{args.split}.npz'
    import numpy as np
    inp=np.load(inp_path,allow_pickle=False)
    if args.trials is None:args.trials=list(range(len(inp['trial_ids'])))
    args.trial=args.trials[0]
    if len(set(args.trials))!=len(args.trials) or any(t<0 or t>=len(inp['trial_ids']) for t in args.trials):
        parser.error('--trials must be unique scene indices in the selected split')
    args.no_video=not args.video
    prefix_function=None
    if any(m in args.methods for m in ['prefix_replan','vision_prefix']):
        if args.prefix_module is None or args.prefix_checkpoint is None:parser.error('Prefix model requires module and checkpoint')
        spec=importlib.util.spec_from_file_location('prefix_inference',args.prefix_module)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        prefix_function=module.predict_remaining
    vision=None
    if any(m in args.methods for m in ['vision_smooth','vision_color','vision_prefix']):
        if args.vision_predictions is not None:vision=np.load(args.vision_predictions,allow_pickle=False)
    mean_path=BASE/'results/sim/inputs/source_checkpoints/mean_residual.npz'
    mean_residual=np.load(mean_path)['residual']
    batch_root=args.output or BASE/'results/sim/live_demo'
    if batch_root.exists() and list(batch_root.rglob('trial_*_result.json')):
        raise FileExistsError('Live demo output already contains results; supply a fresh --output')
    out=batch_root
    out.mkdir(parents=True,exist_ok=True)
    os.environ['OMNI_KIT_ACCEPT_EULA']='YES'
    began=time.perf_counter()
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'width':960,'height':720,'renderer':'RayTracedLighting','extra_args':['--/app/vulkan=false','--/renderer/multiGpu/enabled=false','--/renderer/activeGpu=0']})
    print('APPLICATION_READY',time.perf_counter()-began,flush=True)
    import numpy as np
    from scipy.spatial.transform import Rotation
    from PIL import Image
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import DynamicCuboid,FixedCuboid,VisualSphere
    from isaacsim.core.api.materials import PhysicsMaterial
    from isaacsim.core.prims import RigidPrim
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.robot.manipulators.examples.franka import Franka,KinematicsSolver
    from isaacsim.sensors.camera import Camera
    from pxr import UsdLux,UsdPhysics,PhysxSchema,UsdShade
    import imageio.v2 as imageio
    path=inp['paths'][args.trial].astype(float)
    start=inp['starts'][args.trial].astype(float)
    goal=inp['goals'][args.trial].astype(float)
    world=World(stage_units_in_meters=1.,physics_dt=DT,rendering_dt=1/24)
    world.scene.add_default_ground_plane()
    material=PhysicsMaterial(prim_path='/World/grip_material',static_friction=1.3,dynamic_friction=1.3,restitution=0.)
    cube=world.scene.add(DynamicCuboid(prim_path='/World/cube',name='cube',position=np.array([start[0],start[1],.0205]),size=.04,mass=.05,color=np.array([.95,.43,.12]),physics_material=material))
    bx,by=goal[:2]
    bins=[([bx,by,.005],[.19,.19,.01])]
    for dx,dy,sx,sy in [(0,.09,.095,.005),(0,-.09,.095,.005),(.09,0,.005,.085),(-.09,0,.005,.085)]:
        bins.append(([bx+dx,by+dy,.03],[2*sx,2*sy,.05]))
    bin_objects=[]
    for k,(position,scale) in enumerate(bins):
        bin_objects.append(world.scene.add(FixedCuboid(prim_path=f'/World/bin{k}',name=f'bin{k}',position=np.array(position),size=1.,scale=np.array(scale),color=np.array([.12,.44,.64]),physics_material=material)))
    print('LOADING_FRANKA',ASSET,flush=True)
    robot=world.scene.add(Franka(prim_path='/World/Franka',name='franka',usd_path=ASSET,gripper_open_position=np.array([.04,.04]),gripper_closed_position=np.zeros(2)))
    print('FRANKA_ADDED',flush=True)
    for prim in world.stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            pc=PhysxSchema.PhysxCollisionAPI.Apply(prim)
            pc.CreateContactOffsetAttr(.001)
            pc.CreateRestOffsetAttr(0.)
        if 'panda_leftfinger' in str(prim.GetPath()) or 'panda_rightfinger' in str(prim.GetPath()):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material.material,UsdShade.Tokens.strongerThanDescendants,'physics')
    contact=world.scene.add(RigidPrim(prim_paths_expr='/World/cube',name='cube_contacts',contact_filter_prim_paths_expr=['/World/Franka/panda_leftfinger','/World/Franka/panda_rightfinger'],max_contact_count=64))
    for k,point in enumerate(path[np.linspace(0,len(path)-1,14).astype(int)]):
        world.scene.add(VisualSphere(prim_path=f'/World/path{k}',name=f'path{k}',position=point,radius=.003,color=np.array([.1,.8,.7])))
    UsdLux.DomeLight.Define(world.stage,'/World/light').CreateIntensityAttr(800.)
    eye=np.array([1.20,1.28,1.05]);target=np.array([.32,0,.30])
    z=(eye-target)/np.linalg.norm(eye-target)
    x=np.cross([0,0,1],z);x/=np.linalg.norm(x)
    y=np.cross(z,x)
    xyzw=Rotation.from_matrix(np.column_stack([x,y,z])).as_quat()
    camera=world.scene.add(Camera(prim_path='/World/camera',name='camera',position=eye,resolution=(960,720)))
    world.reset()
    camera.set_world_pose(position=eye,orientation=np.r_[xyzw[3],xyzw[:3]],camera_axes='usd')
    # Camera-only refinement from the archived narrow-lens capture; physics,
    # controller settings and frozen learned trajectories are unchanged.
    camera.set_focal_length(2.2)  # USD focalLength=22; wide enough for arm and bin.
    camera.initialize()
    calibration={'resolution':[960,720],'eye_xyz':eye.tolist(),'look_at_xyz':target.tolist(),
        'quaternion_wxyz':np.r_[xyzw[3],xyzw[:3]].tolist(),'camera_axes':'usd',
        'intrinsics':camera.get_intrinsics_matrix().tolist(),'focal_length':camera.get_focal_length(),
        'units':'meters','bin_floor_size_xyz':[.19,.19,.01],'bin_wall_height_m':.05}
    (batch_root/'calibration.json').write_text(json.dumps(calibration,indent=2))
    robot.set_joint_positions(np.array([0.,-.45,0.,-2.1,0.,1.7,.785398,.04,.04]))
    robot.set_joint_velocities(np.zeros(9))
    robot.get_articulation_controller().set_gains(kps=np.array([4500,4500,3500,3500,2000,2000,2000,5000,5000]),kds=np.array([450,450,350,350,200,200,200,100,100]))
    solver=KinematicsSolver(robot)
    solver.get_kinematics_solver().set_robot_base_pose(*robot.get_world_pose())
    print('PHYSICS_READY',robot.dof_names,flush=True)
    for _ in range(10):
        world.step(render=True)
    all_results=[]
    for method,trial in [(m,t) for m in args.methods for t in args.trials]:
        args.method=method
        args.trial=trial
        out=batch_root/method
        out.mkdir(parents=True,exist_ok=True)
        path=inp['paths'][trial].astype(float)
        start=inp['starts'][trial].astype(float)
        goal=inp['goals'][trial].astype(float)
        initial_goal=goal.copy()
        shift=np.zeros(3) if method=='nominal_reference' else inp['shifts'][trial].astype(float)
        actual_goal=goal+shift
        transport_targets=interpolate(path,960)
        shift_info={}
        observed_xyz=[];observed_phase=[];transport_tcp=[];transport_commands=[]
        trial_started=time.perf_counter()
        # EPISODE BOUNDARY ONLY: reset scene before any approach/grasp/transport.
        # No object state writes occur anywhere within the rollout below.
        world.reset()
        cube.set_world_pose(position=np.array([start[0],start[1],.0205]),orientation=np.array([1.,0.,0.,0.]))
        cube.set_linear_velocity(np.zeros(3))
        cube.set_angular_velocity(np.zeros(3))
        bx,by=goal[:2]
        bin_positions=[[bx,by,.005]]+[[bx+dx,by+dy,.03] for dx,dy in [(0,.09),(0,-.09),(.09,0),(-.09,0)]]
        for obj,pos in zip(bin_objects,bin_positions):
            obj.set_world_pose(position=np.asarray(pos))
        # Visual-only markers follow the current frozen input. They have no collision.
        for k,point in enumerate(path[np.linspace(0,len(path)-1,14).astype(int)]):
            world.scene.get_object(f'path{k}').set_world_pose(position=point)
        robot.set_joint_positions(np.array([0.,-.45,0.,-2.1,0.,1.7,.785398,.04,.04]))
        robot.set_joint_velocities(np.zeros(9))
        robot.get_articulation_controller().set_gains(kps=np.array([4500,4500,3500,3500,2000,2000,2000,5000,5000]),kds=np.array([450,450,350,350,200,200,200,100,100]))
        for _ in range(10):
            world.step(render=False)
        # END EPISODE BOUNDARY RESET. Cube evolves through PhysX contacts only.
        episode_start_time=float(world.current_time)
        measured_step_deltas=[]
        measured_render_deltas=[]
        writer=None if args.no_video else imageio.get_writer(str(out/f'trial_{args.trial:03d}.mp4'),fps=24,codec='libx264',quality=8,macro_block_size=16)
        rows=[]
        step_count=0
        max_z=float(cube.get_world_pose()[0][2])
        max_sides=0
        ik_failures=0
        video_frames=0
        errors=[]
        gpu_samples=[]
        action=None
        def capture(name):
            # A single render after hundreds of non-rendered physics steps can
            # return the previous scene state. Flush RTX/denoiser pipelines at
            # fixed physics time before reading a labeled observation.
            for _ in range(12):
                before=float(world.current_time);world.render()
                measured_render_deltas.append(float(world.current_time)-before)
                assert measured_render_deltas[-1]==0.
            rgba=camera.get_rgba()
            if rgba is None or not rgba.size:raise RuntimeError('Requested RGB capture was empty')
            Image.fromarray(rgba[:,:,:3].astype(np.uint8)).save(out/f'trial_{trial:03d}_{name}.png')
        def bin_clearance(center):
            cube_position,cube_quaternion=cube.get_world_pose()
            cube_rotation=Rotation.from_quat(np.r_[cube_quaternion[1:],cube_quaternion[0]]).as_matrix()
            cube_half=np.abs(cube_rotation)@np.array([.02,.02,.02])
            positions=[center+[0,0,-.095]]+[center+[dx,dy,-.07] for dx,dy in [(0,.09),(0,-.09),(.09,0),(-.09,0)]]
            halves=[[.095,.095,.005],[.095,.005,.025],[.095,.005,.025],[.005,.085,.025],[.005,.085,.025]]
            return float(min(np.max(np.abs(cube_position-p)-np.asarray(h)-cube_half) for p,h in zip(positions,halves)))
        def change_goal():
            current=solver.compute_end_effector_pose(position_only=True)[0]
            if args.capture_shift and method=='smooth_correction':capture('preshift')
            clearance=min(bin_clearance(initial_goal),bin_clearance(actual_goal))
            if clearance<=0:raise RuntimeError(f'Bin shift would overlap cube: clearance={clearance}')
            # EXTERNAL TASK PERTURBATION: relocate static bin only. The cube is
            # never moved/reset/attached; current AABBs are disjoint before/after.
            bx,by=actual_goal[:2]
            moved_positions=[[bx,by,.005]]+[[bx+dx,by+dy,.03] for dx,dy in [(0,.09),(0,-.09),(.09,0),(-.09,0)]]
            for obj,pos in zip(bin_objects,moved_positions):obj.set_world_pose(position=np.asarray(pos))
            if args.capture_shift and method=='smooth_correction':capture('postshift')
            perceived_goal=actual_goal.copy()
            if method in ['vision_smooth','vision_color','vision_prefix']:
                capture('live_observation')
                image_path=(out/f'trial_{trial:03d}_live_observation.png').absolute()
                prediction_path=(out/f'trial_{trial:03d}_live_prediction.json').absolute()
                command=[str(args.fit_python.absolute()),str(args.vision_helper.absolute()),
                    '--image',str(image_path),'--checkpoint',str(args.vision_checkpoint.absolute()),
                    '--output',str(prediction_path)]
                environment=os.environ.copy()
                environment.pop('PYTHONPATH',None);environment.pop('PYTHONHOME',None)
                environment['PATH']=os.pathsep.join(part for part in environment.get('PATH','').split(os.pathsep)
                    if 'codexegoversework' not in part.lower())
                before_inference=float(world.current_time);started_inference=time.perf_counter()
                with (out/f'trial_{trial:03d}_live_inference.log').open('w',encoding='utf-8') as stream:
                    subprocess.run(command,env=environment,stdout=stream,stderr=subprocess.STDOUT,check=True)
                cold_inference_seconds=time.perf_counter()-started_inference
                assert float(world.current_time)==before_inference
                prediction=json.loads(prediction_path.read_text())
                perceived_goal[:2]=prediction['predicted_goal_xy']
                live_info={'helper_command':command,'cold_subprocess_wall_seconds':cold_inference_seconds,
                    'physics_time_advance_during_inference_s':float(world.current_time)-before_inference,
                    'prediction':prediction,'scope':'Current rendered RGB only; helper receives no scene pose or cached prediction. Simulation pauses during cold inference, so no real-time claim.'}
                if vision is not None:
                    index=int(np.flatnonzero(vision['trial_ids']==trial)[0])
                    live_info['cached_goal_xy']=vision['predicted_goal_xy'][index].tolist()
                    live_info['live_minus_cached_goal_l2_m']=float(np.linalg.norm(perceived_goal[:2]-vision['predicted_goal_xy'][index]))
                shift_info['live_vision']=live_info
            kwargs={'observed_xyz':np.asarray(observed_xyz),'observed_phase':np.asarray(observed_phase),
                'start_xyz':start,'goal_xyz':perceived_goal,'checkpoint_path':args.prefix_checkpoint,
                'prefix_fraction':.5,'n_points':101}
            replanning_started=time.perf_counter()
            transport_targets[480:]=replan(method,transport_targets[480:],perceived_goal-initial_goal,
                current,perceived_goal,mean_residual,prefix_function,kwargs)
            assert np.isfinite(transport_targets).all(),'Nonfinite controller target'
            for k,point in enumerate(transport_targets[np.linspace(0,len(transport_targets)-1,14).astype(int)]):
                world.scene.get_object(f'path{k}').set_world_pose(position=point)
            shift_info.update(event_global_time_s=step_count*DT,event_transport_time_s=2.,
                cube_xyz_at_event=cube.get_world_pose()[0].tolist(),tcp_xyz_at_event=current.tolist(),
                actual_goal_xyz=actual_goal.tolist(),perceived_goal_xyz=perceived_goal.tolist(),
                cube_bin_aabb_clearance_m=clearance,
                command_jump_at_event_m=float(np.linalg.norm(transport_targets[480]-transport_targets[479])),
                target_velocity_jump_m_s=float(np.linalg.norm((transport_targets[480]-2*transport_targets[479]+transport_targets[478])/DT)),
                replan_seconds=time.perf_counter()-replanning_started,
                causal_observation_max_phase=max(observed_phase),causal_observation_count=len(observed_phase))
            (out/f'trial_{trial:03d}_shift.json').write_text(json.dumps(shift_info,indent=2))
        def tick(target_xyz,grip,phase,local_step):
            nonlocal step_count,max_z,max_sides,ik_failures,video_frames,action
            if local_step%4==0:
                action,ok=solver.compute_inverse_kinematics(target_position=np.asarray(target_xyz),target_orientation=np.array([0.,1.,0.,0.]),position_tolerance=.0001,orientation_tolerance=.002)
                if not ok:
                    ik_failures+=1
            robot.apply_action(action)
            robot.gripper.apply_action(ArticulationAction(joint_positions=np.array([grip,grip])))
            step_count+=1
            do_render=step_count%10==0
            previous_time=float(world.current_time)
            world.step(render=False)
            measured_step_deltas.append(float(world.current_time)-previous_time)
            assert abs(measured_step_deltas[-1]-DT)<1e-9
            pos=cube.get_world_pose()[0]
            tcp=solver.compute_end_effector_pose(position_only=True)[0]
            force=np.asarray(contact.get_contact_force_matrix(dt=DT)).reshape(-1,3)
            sides=int(np.count_nonzero(np.linalg.norm(force,axis=1)>.001))
            max_sides=max(max_sides,sides)
            max_z=max(max_z,float(pos[2]))
            err=float(np.linalg.norm(tcp-target_xyz))
            if phase=='transport policy':
                errors.append(err)
                transport_tcp.append(tcp.copy());transport_commands.append(np.asarray(target_xyz).copy())
                if local_step<480:
                    observed_xyz.append(tcp.copy());observed_phase.append((local_step+1)/960)
            if do_render:
                rows.append([step_count*DT,phase,*pos,*tcp,*target_xyz,sides,err,*robot.get_joint_positions()])
                if writer is not None:
                    # render() disables playSimulations around the Kit update.
                    # It must not integrate any additional physics steps.
                    previous_render_time=float(world.current_time)
                    world.render()
                    measured_render_deltas.append(float(world.current_time)-previous_render_time)
                    assert measured_render_deltas[-1]==0.
                    rgba=camera.get_rgba()
                    if rgba is not None and rgba.size:
                        frame=Image.fromarray(rgba[:,:,:3].astype(np.uint8))
                        # Clean captured pixels. The presentation editor adds
                        # minimal captions without altering this evidence.
                        writer.append_data(np.asarray(frame));video_frames+=1
                        if step_count in [800,1300,2000,2500]:
                            frame.save(out/f'trial_{trial:03d}_frame_{step_count:04d}.png')
        def segment(points,duration,grip,phase):
            points=np.asarray(points)
            count=round(duration/DT)
            print('PHASE',phase,'cube',cube.get_world_pose()[0].tolist(),flush=True)
            for step in range(count):
                t=step/max(1,count-1)*(len(points)-1)
                k=min(int(t),len(points)-2) if len(points)>1 else 0
                a=t-k
                point=(1-a)*points[k]+a*points[min(k+1,len(points)-1)]
                tick(point,grip,phase,step)
        initial=solver.compute_end_effector_pose(position_only=True)[0]
        above=start+[0,0,.16]
        segment([initial,above],1.8,.04,'scripted approach')
        segment([above,start],1.2,.04,'scripted descent')
        segment([start],.8,0.,'scripted grasp')
        grasp_force=np.asarray(contact.get_contact_force_matrix(dt=DT)).reshape(-1,3)
        grasp_sides=int(np.count_nonzero(np.linalg.norm(grasp_force,axis=1)>.001))
        observed_xyz.append(solver.compute_end_effector_pose(position_only=True)[0].copy());observed_phase.append(0.)
        for transport_step in range(960):
            if transport_step==480:change_goal()
            tick(transport_targets[transport_step],0.,'transport policy',transport_step)
        path=transport_targets
        segment([path[-1]],.35,0.,'settle before release')
        before_release=cube.get_world_pose()[0].copy()
        segment([path[-1]],.5,.04,'scripted release')
        segment([path[-1],path[-1]+[0,0,.16]],.8,.04,'scripted retreat')
        segment([path[-1]+[0,0,.16]],1.,.04,'settle and evaluate')
        final=cube.get_world_pose()[0]
        velocity=cube.get_linear_velocity()
        goal=actual_goal
        inside=bool(abs(final[0]-goal[0])<.065 and abs(final[1]-goal[1])<.065 and .022<final[2]<.065)
        lift=bool(max_z>.075)
        gpu=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout.strip()
        result={'backend':'Isaac Sim 4.5.0.0 / PhysX, Direct3D12 RTX rendering','method':args.method,'trial_id':int(inp['trial_ids'][args.trial]),'scene_seed':int(inp['scene_seed']),'supplementary_single_trial':False,'scene_set':'frozen paired cross-backend test scenes','success':bool(inside and lift and np.linalg.norm(velocity)<.08),'inside_bin':inside,'lift_success':lift,'start_xyz':start.tolist(),'goal_xyz':goal.tolist(),'final_cube_xyz':final.tolist(),'pre_release_cube_xyz':before_release.tolist(),'destination_error_m':float(np.linalg.norm(final[:2]-goal[:2])),'max_cube_height_m':max_z,'grasp_contact_sides_at_close':grasp_sides,'max_grasp_contact_sides':max_sides,'transport_tcp_rmse_m':float(np.sqrt(np.mean(np.square(errors)))),'final_speed_m_s':float(np.linalg.norm(velocity)),'ik_failed_queries':ik_failures,'video_frames':video_frames,'simulated_seconds':step_count*DT,'rollout_wall_seconds':time.perf_counter()-trial_started,'gpu_memory_and_utilization_observed':gpu,'input_sha256':hashlib.sha256(inp_path.read_bytes()).hexdigest(),'simulator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'robot_asset_url':ASSET,'physics_timestep_s':DT,'ik':'NVIDIA Lula Franka right_gripper frame; positions from exact frozen policy path, no post-inference shaping','disclosure':'Frozen paired Isaac benchmark; separate from 400 PyBullet trials. Trial0 was also used for prior integration checks. Learned transport only. Scripted approach/grasp/release/IK and oracle simulator state. Cube state reset only at episode boundaries; no within-episode attachment, weld or teleport.'}
        result['physics_gpu_dynamics_enabled']=bool(world.get_physics_context().is_gpu_dynamics_enabled())
        result.update(supplementary_single_trial=True,
            physics_stepping_matches_milestone=True,
            episode_start_simulator_time_s=episode_start_time,
            episode_end_simulator_time_s=float(world.current_time),
            measured_episode_simulator_seconds=float(world.current_time)-episode_start_time,
            measured_step_delta_min_s=min(measured_step_deltas),
            measured_step_delta_max_s=max(measured_step_deltas),
            measured_render_delta_max_s=max(measured_render_deltas) if measured_render_deltas else None,
            render_calls=len(measured_render_deltas),
            controller_source_sha256=hashlib.sha256((Path(__file__).with_name('controllers_final.py')).read_bytes()).hexdigest(),
            selected_trial_id=trial,
            burned_in_captions=False,
            disclosure='New paired dynamic-goal experiment. Bin is externally relocated at2s transport. Cube never moved/reset/attached within an episode. Common scripted approach/grasp/release/IK. Updated bin position is oracle except vision arm; prefix arm uses causal measured TCP prefix.')
        tcp_array=np.asarray(transport_tcp)
        result.update(split=args.split,initial_goal_xyz=initial_goal.tolist(),shift_xyz=shift.tolist(),
            perturbation=shift_info,supplementary_single_trial=bool(args.video),scene_set='new paired dynamic-goal scenes',
            max_transport_tcp_speed_m_s=float(np.linalg.norm(np.diff(tcp_array,axis=0)/DT,axis=1).max()),
            max_transport_tcp_acceleration_m_s2=float(np.linalg.norm(np.diff(tcp_array,n=2,axis=0)/DT**2,axis=1).max()),
            prefix_checkpoint_sha256=hashlib.sha256(args.prefix_checkpoint.read_bytes()).hexdigest() if method in ['prefix_replan','vision_prefix'] else None,
            prefix_module_sha256=hashlib.sha256(args.prefix_module.read_bytes()).hexdigest() if method in ['prefix_replan','vision_prefix'] else None,
            vision_predictions_sha256=hashlib.sha256(args.vision_predictions.read_bytes()).hexdigest() if args.vision_predictions is not None else None,
            live_vision_checkpoint_sha256=hashlib.sha256(args.vision_checkpoint.read_bytes()).hexdigest(),
            live_vision_helper_sha256=hashlib.sha256(args.vision_helper.read_bytes()).hexdigest(),
            live_vision_model_source_sha256=hashlib.sha256((args.vision_helper.parent/'learn_heatmap.py').read_bytes()).hexdigest(),
            is_live_inference_demonstration=True,
            counted_in_benchmark=False)
        result['ik']='NVIDIA Lula Franka right_gripper IK drives physical joints. Suffix is predicted from causal TCP history and live RGB-estimated goal; scripted grasp/release are shared.'
        result['scene_set']='Selected repeat of an existing paired scene for live integration demonstration'
        np.savez_compressed(out/f'trial_{trial:03d}_transport.npz',targets=np.asarray(transport_commands),
            measured_tcp=tcp_array,observed_xyz=np.asarray(observed_xyz),observed_phase=np.asarray(observed_phase))
        if writer is not None:
            writer.close()
        with (out/f'trial_{args.trial:03d}_states.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['time_s','phase','cube_x','cube_y','cube_z','tcp_x','tcp_y','tcp_z','target_x','target_y','target_z','contact_sides','tcp_error_m']+[f'q{i}' for i in range(9)]);w.writerows(rows)
        (out/f'trial_{args.trial:03d}_result.json').write_text(json.dumps(result,indent=2))
        print('ISAAC_ROLLOUT_RESULT',json.dumps(result),flush=True)
        all_results.append(result)
        (batch_root/('worker_'+'_'.join(args.methods)+'_all_trials.json')).write_text(json.dumps(all_results,indent=2))
        print('BATCH_PROGRESS',len(all_results),'seconds',time.perf_counter()-began,flush=True)
    summaries=[]
    for method in args.methods:
        trials=[r for r in all_results if r['method']==method]
        summary={'method':method,'num_trials':len(trials),'num_success':sum(r['success'] for r in trials),'num_inside_bin':sum(r['inside_bin'] for r in trials),'success_rate':float(np.mean([r['success'] for r in trials])),'mean_destination_error_m':float(np.mean([r['destination_error_m'] for r in trials])),'mean_transport_tcp_rmse_m':float(np.mean([r['transport_tcp_rmse_m'] for r in trials])),'rollout_wall_seconds':sum(r['rollout_wall_seconds'] for r in trials)}
        (batch_root/method/'trials.json').write_text(json.dumps(trials,indent=2))
        (batch_root/method/'summary.json').write_text(json.dumps(summary,indent=2))
        summaries.append(summary)
    report={'backend':'Isaac Sim4.5 / PhysX dynamics; GPU-dynamics flag recorded per trial','scene_seed':int(inp['scene_seed']),'split':args.split,'num_rollouts':len(all_results),'wall_seconds_including_one_startup':time.perf_counter()-began,'methods':summaries,'note':'New fixed paired scenes. Bin is externally shifted at2s transport; cube evolves by contact physics. All methods share original endpointBC path until the event. No test-driven tuning.'}
    report.update(backend='Isaac Sim4.5 / CPU PhysX dynamics and D3D12 RTX rendering',
        selected_trial_ids=args.trials,
        purpose='Separate live perception-to-actuation demonstration; selected repeat is not counted in benchmark statistics.')
    (batch_root/('worker_'+'_'.join(args.methods)+'_summary.json')).write_text(json.dumps(report,indent=2))
    print('BATCH_SUMMARY',json.dumps(report),flush=True)
    app.close()


if __name__=='__main__':
    main()
