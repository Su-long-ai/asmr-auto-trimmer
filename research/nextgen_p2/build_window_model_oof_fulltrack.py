from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path:sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core

def key(src):return hashlib.sha256(src.lower().encode("utf-8")).hexdigest()[:24]

def rolling_unit(F,centers,span_s):
    F=np.asarray(F,np.float32);c=np.asarray(centers,float);n=len(F)
    if n==0:return F.copy()
    stride=float(np.median(np.diff(c))) if n>1 else 1.0
    half=max(0,int(round((span_s/stride-1)/2)))
    cs=np.vstack([np.zeros((1,F.shape[1]),np.float32),np.cumsum(F,axis=0,dtype=np.float32)])
    ii=np.arange(n);a=np.maximum(0,ii-half);b=np.minimum(n,ii+half+1)
    out=(cs[b]-cs[a])/(b-a)[:,None]
    out/=np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-9)
    return out.astype(np.float32)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    z=np.load(args.data,allow_pickle=False)
    A={"X2":z["X2"],"X6":z["X6"],"X12":z["X12"]}
    y=z["y"].astype(np.int8);w=z["weight"].astype(float)
    fold=z["fold"].astype(int);groups=z["group"].astype(str);sources=z["source"].astype(str)
    srcmeta={}
    for s,g,f in zip(sources,groups,fold):srcmeta[s]=(g,int(f))
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[];t0=time.time()
    for of in sorted(set(fold.tolist())):
        tr=np.flatnonzero(fold!=of)
        pcas={};pcs=[];scales=("X2","X6","X12")
        for kk in scales:
            arr=np.asarray(A[kk][tr],np.float32)
            pca=PCA(n_components=min(64,len(tr)-1,arr.shape[1]),svd_solver="randomized",random_state=0)
            Z=pca.fit_transform(arr)
            pcas[kk]=pca;pcs.append(Z[:,:32])
        M=np.concatenate(pcs,axis=1)
        scaler=StandardScaler().fit(M);M=scaler.transform(M)
        model=LogisticRegression(C=.1,max_iter=4000,random_state=0)
        model.fit(M,y[tr],sample_weight=w[tr])

        held=[(s,g) for s,(g,f) in srcmeta.items() if f==of]
        for src,g in held:
            F,c,dur,info=core.extract_decision_features(Path(src))
            F=np.asarray(F,np.float32);c=np.asarray(c,float)
            F6=rolling_unit(F,c,6.0);F12=rolling_unit(F,c,12.0)
            mats=[]
            for kk,V in (("X2",F),("X6",F6),("X12",F12)):
                mats.append(pcas[kk].transform(V)[:,:32])
            X=scaler.transform(np.concatenate(mats,axis=1))
            pp=model.predict_proba(X)[:,1].astype(np.float32)
            fp=args.out/f"{key(src)}.npz"
            np.savez_compressed(fp,centers=c,p_keep=pp,duration=np.float64(dur))
            rows.append({"source":src,"group":g,"fold":int(of),"file":fp.name,
                         "windows":len(pp),"duration_s":float(dur),"cache_hit":bool(info.get("cache_hit")),
                         "p_min":float(pp.min()),"p_max":float(pp.max()),"p_mean":float(pp.mean())})
        print("FOLD",of,"sources",len(held),"rows",len(rows),flush=True)
    out={"schema":"asmr_nextgen_p2_oof_window_multiscale_fulltrack_v1",
         "model":"window_multi_lr_pca32x3_C0.1","sources":len(rows),
         "total_audio_hours":sum(r["duration_s"] for r in rows)/3600,
         "all_cache_hits":all(r["cache_hit"] for r in rows),"rows":rows,"elapsed_s":time.time()-t0}
    (args.out/"index.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:out[k] for k in ("sources","total_audio_hours","all_cache_hits","elapsed_s")},indent=2))
if __name__=="__main__":main()
