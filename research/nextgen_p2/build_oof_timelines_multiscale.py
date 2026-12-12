from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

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
    out=np.empty_like(F)
    for i in range(n):
        a=max(0,i-half);b=min(n,i+half+1)
        v=(cs[b]-cs[a])/max(1,b-a)
        norm=max(float(np.linalg.norm(v)),1e-9)
        out[i]=v/norm
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    z=np.load(args.data)
    X=z["X"].astype(np.float32);y=z["y"].astype(np.int8);w=z["duration"].astype(float)
    fold=z["fold"].astype(int);groups=z["group"].astype(str);sources=z["source"].astype(str)
    srcmeta={}
    for s,g,f in zip(sources,groups,fold):srcmeta[s]=(g,int(f))
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[];t0=time.time()
    for of in sorted(set(fold.tolist())):
        tr=fold!=of
        pca=PCA(n_components=64,svd_solver="randomized",random_state=0)
        Z=pca.fit_transform(X[tr])
        model=LogisticRegression(C=1.0,max_iter=5000,random_state=0)
        model.fit(Z,y[tr],sample_weight=w[tr])
        held=[(s,g) for s,(g,f) in srcmeta.items() if f==of]
        for src,g in held:
            F,c,dur,info=core.extract_decision_features(Path(src))
            F=np.asarray(F,np.float32);c=np.asarray(c,float)
            F6=rolling_unit(F,c,6.0);F12=rolling_unit(F,c,12.0)
            p2=model.predict_proba(pca.transform(F))[:,1].astype(np.float32)
            p6=model.predict_proba(pca.transform(F6))[:,1].astype(np.float32)
            p12=model.predict_proba(pca.transform(F12))[:,1].astype(np.float32)
            fp=args.out/f"{key(src)}.npz"
            np.savez_compressed(fp,centers=c,p2=p2,p6=p6,p12=p12,duration=np.float64(dur))
            rows.append({"source":src,"group":g,"fold":int(of),"file":fp.name,
                         "windows":len(c),"duration_s":float(dur),"cache_hit":bool(info.get("cache_hit"))})
        print("FOLD",of,"sources",len(held),flush=True)
    out={"schema":"asmr_nextgen_p2_oof_multiscale_timelines_v1","sources":len(rows),
         "total_audio_hours":sum(r["duration_s"] for r in rows)/3600,
         "all_cache_hits":all(r["cache_hit"] for r in rows),"rows":rows,"elapsed_s":time.time()-t0}
    (args.out/"index.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:out[k] for k in ("sources","total_audio_hours","all_cache_hits","elapsed_s")},indent=2))
if __name__=="__main__":main()
