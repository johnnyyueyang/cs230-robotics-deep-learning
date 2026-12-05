"""Pure NumPy online adapter for frozen EgoVerse future-motion predictors.

Only supplied start/goal geometry and observations at or before prefix_fraction
are read. No simulator, Torch, or future observation is required at deployment.
"""
from pathlib import Path
import numpy as np

def causal_tokens(observed_xyz, observed_phase, start_xyz, goal_xyz, prefix_fraction, count=16):
    xyz=np.asarray(observed_xyz,dtype=float);phase=np.asarray(observed_phase,dtype=float)
    start=np.asarray(start_xyz,dtype=float);goal=np.asarray(goal_xyz,dtype=float)
    delta=goal-start;d=float(np.linalg.norm(delta[:2]))
    if d<1e-6:raise ValueError('Horizontal start-goal distance must be nonzero.')
    ux=np.r_[delta[:2]/d,0.];uy=np.array([-ux[1],ux[0],0.]);rotation=np.stack([ux,uy,[0.,0.,1.]],axis=1)
    alpha=float(prefix_fraction)
    if not 0<=alpha<1:raise ValueError('prefix_fraction must be in [0,1).')
    if alpha==0:tokens=np.zeros((count,4),dtype='float32')
    else:
        valid=(phase>=0)&(phase<=alpha+1e-12)&np.isfinite(xyz).all(1)&np.isfinite(phase)
        xyz=xyz[valid];phase=phase[valid]
        if len(phase)==0:raise ValueError('No valid past observations.')
        order=np.argsort(phase,kind='stable');phase=phase[order];xyz=xyz[order]
        grid=np.linspace(0,alpha,count)
        indices=np.maximum(0,np.searchsorted(phase,grid,side='right')-1)
        # Before the first timestamp, use the supplied initial task position.
        sampled=xyz[indices].copy();times=phase[indices].copy()
        before=grid<phase[0];sampled[before]=start;times[before]=0.
        tokens=np.c_[(sampled-start)@rotation/d,times].astype('float32')
    geometry=np.array([d,delta[2]/d,alpha],dtype='float32')
    return tokens,geometry,rotation

def sigmoid(x):return 1./(1.+np.exp(-np.clip(x,-60,60)))
def silu(x):return x*sigmoid(x)

def canonical_predict(tokens,geometry,phases,weights):
    tokens=np.asarray(tokens,dtype='float32');geometry=np.asarray(geometry,dtype='float32')
    phases=np.asarray(phases,dtype='float32')
    def linear(x,name):return x@weights[name+'.weight'].T+weights[name+'.bias']
    kind=str(weights['model_kind'])
    if kind=='prefix_mlp':
        context=linear(silu(linear(tokens.reshape(-1),'encoder.0')),'encoder.2')
    elif kind=='prefix_gru':
        hidden=np.zeros(weights['gru.weight_hh_l0'].shape[1],dtype='float32')
        for item in tokens:
            ii=item@weights['gru.weight_ih_l0'].T+weights['gru.bias_ih_l0']
            hh=hidden@weights['gru.weight_hh_l0'].T+weights['gru.bias_hh_l0']
            ir,iz,inn=np.split(ii,3);hr,hz,hn=np.split(hh,3)
            reset=sigmoid(ir+hr);update=sigmoid(iz+hz);candidate=np.tanh(inn+reset*hn)
            hidden=(1-update)*candidate+update*hidden
        context=hidden
    else:raise ValueError(kind)
    alpha=float(geometry[2]);u=(phases-alpha)/(1-alpha)
    x=np.c_[np.broadcast_to(context,(len(phases),len(context))),np.broadcast_to(geometry,(len(phases),3)),phases,u]
    residual=linear(silu(linear(silu(linear(x,'decoder.0')),'decoder.2')),'decoder.4')
    anchor=tokens[-1,:3];goal=np.array([1.,0.,geometry[1]],dtype='float32')
    baseline=(1-u[:,None])*anchor+u[:,None]*goal
    return baseline+4*u[:,None]*(1-u[:,None])*residual

def predict_remaining(observed_xyz,observed_phase,start_xyz,goal_xyz,checkpoint_path,prefix_fraction=.5,n_points=101):
    """Return n_points world XYZ targets, including current point and new goal.

    observed_phase refers to progress in the original full transport (0 to1),
    e.g. elapsed_transport_seconds/4. start_xyz remains the original grasp start;
    goal_xyz may be an updated supplied goal. The final observed phase should
    equal prefix_fraction. Only causal observations are retained.
    """
    tokens,geometry,rotation=causal_tokens(observed_xyz,observed_phase,start_xyz,goal_xyz,prefix_fraction)
    with np.load(Path(checkpoint_path),allow_pickle=False) as a:weights={k:a[k] for k in a.files}
    phases=np.linspace(prefix_fraction,1,n_points,dtype='float32')
    q=canonical_predict(tokens,geometry,phases,weights)
    return np.asarray(start_xyz)+q@rotation.T*float(geometry[0])

