"""Clip-consistent, non-mirroring augmentation and keypoint features.

Input source: MediaPipe normalized image xyz, two hand slots and pose 33; no
assumption that a slot's anatomical handedness is error-free. No augmentation
is applied to validation/test. Preserve absent-hand frames and mask explicitly.
"""
import numpy as np

HAND_WIDTH=126;BODY_WIDTH=84;POSE_WIDTH=10;NUM_CONT=220;N_INPUT=225
POSE_POINTS=(0,11,12,13,14)

def coherent_augment(h,pose,mask,rng,spatial_p=.8,temporal_p=.8):
    """Uniform positive global affine and positive speed per whole clip.

    No horizontal/vertical reflections, rotations, hand swap, independent jitter,
    crop, reverse, frame shuffling, anatomical perturbation or hand dropout.
    Spatial proposals that put any observed hand point or shoulder outside the
    image are rejected. Different clips receive independent parameters.
    """
    h=h.copy();pose=pose.copy();mask=mask.copy();transformed=False
    if rng.random()<spatial_p:
        scale=float(rng.uniform(.94,1.06));dx=float(rng.uniform(-.04,.04));dy=float(rng.uniform(-.04,.04))
        h2=h.copy();p2=pose.copy()
        h2[...,:2]=(h2[...,:2]-.5)*scale+np.array([.5+dx,.5+dy],np.float32)
        h2[...,2]*=scale
        p2[...,:2]=(p2[...,:2]-.5)*scale+np.array([.5+dx,.5+dy],np.float32)
        # Compare observed hands and shoulders only; no clipping or truncation.
        hand_pts=h2[mask[:,:2]];shoulders=p2[mask[:,2]][:,[11,12],:2]
        h_ok=not hand_pts.size or (np.all(hand_pts[...,:2]>=0) and np.all(hand_pts[...,:2]<=1))
        p_ok=not shoulders.size or (np.all(shoulders>=0) and np.all(shoulders<=1))
        if h_ok and p_ok:
            h=h2;pose=p2;transformed=True
            h[~mask[:,:2]]=0;pose[~mask[:,2]]=0
    speed=1.0
    if len(h)>1 and rng.random()<temporal_p:
        speed=float(rng.uniform(.9,1.1));n=max(1,int(round(len(h)/speed)))
        # A single monotone time transform for every feature and mask.
        idx=np.rint(np.linspace(0,len(h)-1,n)).astype(np.int64)
        h=h[idx];pose=pose[idx];mask=mask[idx]
    return h,pose,mask,{'affine_applied':transformed,'speed':speed}

def build_features(h,pose,mask,width,height):
    """Return (T,225) and continuous-feature validity; no frame deletion."""
    h=np.asarray(h,np.float32);pose=np.asarray(pose,np.float32);mask=np.asarray(mask,bool)
    n=len(h)
    if h.shape!=(n,2,21,3) or pose.shape!=(n,33,3) or mask.shape!=(n,3) or not width>0 or not height>0:raise ValueError('invalid shapes or frame size')
    # Correct the x axis for image aspect ratio; z is scaled like image x.
    aspect=float(width)/height;hands=h.copy();hands[:,:,:,0]*=aspect;hands[:,:,:,2]*=aspect
    pp=pose[:,:,:2].copy();pp[:,:,0]*=aspect
    center=(pp[:,11]+pp[:,12])*.5;span=np.linalg.norm(pp[:,11]-pp[:,12],axis=1)
    pose_valid=mask[:,2] & np.isfinite(span) & (span>=.05)
    body_valid=mask[:,:2] & pose_valid[:,None]
    body=np.zeros((n,2,21,2),np.float32)
    for k in range(2):
        b=body_valid[:,k];body[b,k]=(hands[b,k,:,:2]-center[b,None,:])/span[b,None,None]
    torso=np.zeros((n,len(POSE_POINTS),2),np.float32);v=pose_valid
    torso[v]=(pp[v][:,POSE_POINTS,:]-center[v,None,:])/span[v,None,None]
    # Preserve missing slots as zeros; a coordinate value of zero is not a mask.
    hands=hands*mask[:,:2,None,None]
    abs_hand=hands.reshape(n,HAND_WIDTH);relative=body.reshape(n,BODY_WIDTH);torso=torso.reshape(n,POSE_WIDTH)
    cont=np.concatenate((abs_hand,relative,torso),axis=1)
    valid=np.concatenate((np.repeat(mask[:,:2],63,axis=1),np.repeat(body_valid,42,axis=1),np.repeat(pose_valid[:,None],10,axis=1)),axis=1)
    bits=np.concatenate((mask[:,:2],body_valid,pose_valid[:,None]),axis=1).astype(np.float32)
    out=np.concatenate((cont,bits),axis=1).astype(np.float32)
    assert out.shape==(n,N_INPUT) and valid.shape==(n,NUM_CONT)
    return out,valid

def standardize(x,valid,mean,std):
    x=x.copy();x[:,:NUM_CONT]=((x[:,:NUM_CONT]-mean)/std)*valid
    return x
