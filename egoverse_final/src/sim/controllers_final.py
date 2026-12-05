"""Frozen analytical feedback rules; no simulator access or test-driven tuning."""
import numpy as np

METHODS=['nominal_reference','frozen','abrupt_switch','smooth_correction','line_replan','mean_replan','prefix_replan','vision_smooth','vision_color','vision_prefix']

def interpolate(points,count):
    points=np.asarray(points,dtype=float)
    phase=np.linspace(0,len(points)-1,count)
    lower=np.minimum(phase.astype(int),len(points)-2)
    frac=phase-lower
    return points[lower]*(1-frac[:,None])+points[lower+1]*frac[:,None]

def replan(method,base_remaining,shift,current_xyz,new_goal,mean_residual,prefix_function=None,prefix_kwargs=None):
    """Return480 targets for the last2s. All prefix observations are causal."""
    base_remaining=np.asarray(base_remaining);n=len(base_remaining)
    u=np.linspace(0,1,n)[:,None]
    if method in ['frozen','nominal_reference']:return base_remaining.copy()
    if method=='abrupt_switch':return base_remaining+shift
    if method in ['smooth_correction','vision_smooth','vision_color']:
        smooth=10*u**3-15*u**4+6*u**5
        return base_remaining+smooth*shift
    if method=='line_replan':return current_xyz+(new_goal-current_xyz)*u
    if method=='mean_replan':
        displacement=new_goal-current_xyz;distance=np.linalg.norm(displacement[:2])
        ux=np.r_[displacement[:2]/max(distance,1e-8),0.]
        uy=np.array([-ux[1],ux[0],0.]);rotation=np.column_stack([ux,uy,[0,0,1]])
        residual=interpolate(mean_residual,n)
        # Mean residual has zero endpoints structurally; do not clip or tune it.
        return current_xyz+displacement*u+(residual@rotation.T)*distance
    if method in ['prefix_replan','vision_prefix']:
        return interpolate(prefix_function(**prefix_kwargs),n)
    raise ValueError(method)
