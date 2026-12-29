from __future__ import annotations
import hashlib,json,subprocess,sys,time
from pathlib import Path
import numpy as np,torch

HERE=Path(__file__).resolve().parent
DCACHE=HERE/".v2_shadow_cache"/"m2d_decision_v1"
from runtime_paths import m2d_repo,m2d_runtime_checkpoint,m2d_torchscript
M2D_TORCHSCRIPT=m2d_torchscript()
M2D_REPO=m2d_repo() if M2D_TORCHSCRIPT is None else None
WEIGHT=m2d_runtime_checkpoint() if M2D_TORCHSCRIPT is None else None
SR=16000
BLOCK_S=10.0
BLOCK_N=int(SR*BLOCK_S)
FRAME_S=10/62
POOL_S=2.0
STRIDE_S=1.0
WIN=max(1,round(POOL_S/FRAME_S))
STR=max(1,round(STRIDE_S/FRAME_S))

def hidden_run(args,**kw):
    if hasattr(subprocess,"CREATE_NO_WINDOW"):
        kw.setdefault("creationflags",subprocess.CREATE_NO_WINDOW)
    return subprocess.run(args,**kw)

def fkey(p):
    p=Path(p);st=p.stat()
    return hashlib.sha256(f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()

_M2D_MODEL=None

def get_m2d_model():
    global _M2D_MODEL
    if _M2D_MODEL is None:
        if not torch.cuda.is_available():
            raise RuntimeError("V9 preference runtime requires CUDA for M2D inference")
        if M2D_TORCHSCRIPT is not None:
            _M2D_MODEL=torch.jit.load(
                str(M2D_TORCHSCRIPT),map_location="cpu"
            ).cuda().eval()
        else:
            if str(M2D_REPO) not in sys.path:
                sys.path.insert(0,str(M2D_REPO))
            from examples.portable_m2d import PortableM2D
            _M2D_MODEL=PortableM2D(str(WEIGHT)).cuda().eval()
    return _M2D_MODEL

def pool(frames):
    T=len(frames)
    if T<=WIN:
        ss=[0];w=min(WIN,T)
    else:
        ss=list(range(0,T-WIN+1,STR));w=WIN
        if ss[-1]!=T-WIN:ss.append(T-WIN)
    X=np.stack([frames[s:s+w].mean(0) for s in ss]).astype(np.float32)
    X/=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-9)
    centers=np.asarray(ss,dtype=float)*FRAME_S+w*FRAME_S/2
    return X,centers

def extract_decision_features(src:Path):
    DCACHE.mkdir(parents=True,exist_ok=True)
    src=Path(src)
    k=fkey(src);cp=DCACHE/f"{k}.npz"
    if cp.is_file() and cp.stat().st_size>0:
        z=np.load(cp)
        return (z["features"].astype(np.float32),z["centers"].astype(np.float64),
                float(z["duration"]),{"cache_hit":True,"cache_kind":"decision",
                                     "decode_s":0.0,"encode_s":0.0})

    t=time.perf_counter()
    q=hidden_run(["ffmpeg","-v","error","-i",str(src),"-ac","1","-ar",str(SR),
                  "-f","f32le","pipe:1"],
                 stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
    audio=np.frombuffer(q.stdout,dtype="<f4").copy()
    decode_s=time.perf_counter()-t
    duration=len(audio)/SR
    clips=[];valid=[]
    for i in range(0,len(audio),BLOCK_N):
        z=audio[i:i+BLOCK_N];valid.append(len(z))
        clips.append(np.pad(z,(0,max(0,BLOCK_N-len(z))))[:BLOCK_N].astype(np.float32))

    model=get_m2d_model();parts=[];t=time.perf_counter()
    for i in range(0,len(clips),6):
        b=torch.from_numpy(np.stack(clips[i:i+6])).cuda()
        with torch.inference_mode():
            ff=model(b).float().cpu().numpy()
        for one,v in zip(ff,valid[i:i+6]):
            nv=max(1,min(len(one),int(np.ceil(v/BLOCK_N*len(one)))))
            parts.append(one[:nv].astype(np.float16))
    encode_s=time.perf_counter()-t
    frames=np.concatenate(parts).astype(np.float32)
    X,c=pool(frames)
    np.savez(cp,features=X.astype(np.float32),centers=c.astype(np.float64),
             duration=np.float64(duration),source_frames=np.int64(len(frames)))
    return X,c,duration,{"cache_hit":False,"cache_kind":"decision",
                          "decode_s":decode_s,"encode_s":encode_s}
