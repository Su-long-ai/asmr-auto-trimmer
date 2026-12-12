from __future__ import annotations
import argparse,csv,json,subprocess,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np,torch

sys.path.insert(0,r"D:\cpod\third_party\audiosetfit\src")
from audiosetfit import AudioSetFitModel

SR=48000
WIN=2*SR
MODEL=Path(r"D:\cpod\speech_vad_eval\models\clap_htsat_unfused")
OLD=Path(r"D:\cpod\speech_vad_eval\stereo_clap_v4_textonly_pre_v31_train_cache_v1.npz")

def run(args,**kw):
    if hasattr(subprocess,"CREATE_NO_WINDOW"):
        kw.setdefault("creationflags",subprocess.CREATE_NO_WINDOW)
    return subprocess.run(args,**kw)

def decode_block(src:Path,a:float,b:float):
    q=run(["ffmpeg","-v","error","-ss",f"{a:.6f}","-t",f"{b-a:.6f}","-i",str(src),
           "-map","0:a:0","-ac","2","-ar",str(SR),"-f","f32le","pipe:1"],
          stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
    x=np.frombuffer(q.stdout,dtype="<f4")
    if x.size%2:x=x[:-1]
    return x.reshape(-1,2).copy()

def merge_ranges(items,gap=2.0):
    # items: (idx, center)
    z=sorted((max(0.,c-1.),c+1.,i,c) for i,c in items)
    out=[]
    for a,b,i,c in z:
        if not out or a>out[-1][1]+gap:
            out.append([a,b,[(i,c)]])
        else:
            out[-1][1]=max(out[-1][1],b);out[-1][2].append((i,c))
    return out

def build_x(left,right,te,rms3):
    sl=left@te.T;sr=right@te.T;txt=[]
    for k in range(te.shape[0]):
        txt.extend([np.maximum(sl[:,k],sr[:,k]),np.minimum(sl[:,k],sr[:,k]),
                    np.abs(sl[:,k]-sr[:,k]),(sl[:,k]+sr[:,k])*.5])
    txt=np.stack(txt,axis=1)
    cross=np.maximum(sl[:,0]+sr[:,2],sr[:,0]+sl[:,2])
    cross2=np.maximum(sl[:,1]+sr[:,3],sr[:,1]+sl[:,3])
    same=np.maximum(sl[:,0]+sl[:,2],sr[:,0]+sr[:,2])
    same2=np.maximum(sl[:,1]+sl[:,3],sr[:,1]+sr[:,3])
    o1=(sl[:,0]-sl[:,2])+(sr[:,2]-sr[:,0]);o2=(sr[:,0]-sr[:,2])+(sl[:,2]-sl[:,0])
    cm=np.stack([cross,cross2,same,same2,cross-same,cross2-same2,np.maximum(o1,o2)],axis=1)
    return np.concatenate([txt,cm,rms3],axis=1).astype(np.float32)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--windows",type=Path,required=True)
    ap.add_argument("--oof",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--lo",type=float,default=.2);ap.add_argument("--hi",type=float,default=.8)
    args=ap.parse_args()
    z=np.load(args.windows,allow_pickle=False)
    rows=list(csv.DictReader(args.oof.open(encoding="utf-8-sig")))
    if len(rows)!=len(z["y"]):raise RuntimeError("alignment length")
    p=np.asarray([float(r["p_multi_lr"]) for r in rows])
    mask=(p>=args.lo)&(p<=args.hi);ids=np.flatnonzero(mask)
    src=z["source"].astype(str);center=z["center"].astype(float)
    by=defaultdict(list)
    for i in ids:by[src[i]].append((int(i),float(center[i])))
    old=np.load(OLD,allow_pickle=False);te=old["text_embeddings"].astype(np.float32)

    t0=time.time()
    model=AudioSetFitModel.from_pretrained(str(MODEL),labels=["not_preferred","preferred"],
             device="cuda" if torch.cuda.is_available() else "cpu")
    load_s=time.time()-t0
    pos={int(g):j for j,g in enumerate(ids)}
    L=np.empty((len(ids),512),np.float32);R=np.empty_like(L);rms3=np.empty((len(ids),3),np.float32)
    done=0
    for si,(ss,items) in enumerate(by.items(),1):
        clipsL=[];clipsR=[];order=[]
        for a,b,members in merge_ranges(items):
            wave=decode_block(Path(ss),a,b)
            for gi,c in members:
                st=int(round((c-1.-a)*SR));st=max(0,st)
                l=wave[st:st+WIN,0];r=wave[st:st+WIN,1]
                if len(l)<WIN:l=np.pad(l,(0,WIN-len(l)))
                if len(r)<WIN:r=np.pad(r,(0,WIN-len(r)))
                l=np.asarray(l[:WIN],np.float32);r=np.asarray(r[:WIN],np.float32)
                clipsL.append(l);clipsR.append(r);order.append(gi)
        e=np.asarray(model.encode(clipsL+clipsR,batch_size=16,show_progress_bar=False),np.float32)
        n=len(order)
        for j,gi in enumerate(order):
            k=pos[gi];L[k]=e[j];R[k]=e[n+j]
            lr=float(np.sqrt(np.mean(clipsL[j]**2)+1e-12));rr=float(np.sqrt(np.mean(clipsR[j]**2)+1e-12))
            ll=np.log10(lr+1e-8);rrl=np.log10(rr+1e-8);rms3[k]=[ll,rrl,abs(ll-rrl)]
        done+=n
        if si%5==0 or si==len(by):
            print(f"{si}/{len(by)} sources windows={done}/{len(ids)} elapsed={time.time()-t0:.1f}s",flush=True)

    X=build_x(L,R,te,rms3)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out,indices=ids.astype(np.int32),X=X,left=L.astype(np.float16),right=R.astype(np.float16),
      rms3=rms3,y=z["y"][ids],weight=z["weight"][ids],source=src[ids],group=z["group"][ids],
      center=center[ids],fold=z["fold"][ids],p_base=p[ids])
    meta={"schema":"asmr_nextgen_p1_uncertain_clap_v1","rows":len(ids),"sources":len(by),"dim":int(X.shape[1]),
          "lo":args.lo,"hi":args.hi,"load_s":load_s,"elapsed_s":time.time()-t0}
    args.out.with_suffix(".json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(meta,indent=2))
if __name__=="__main__":main()
