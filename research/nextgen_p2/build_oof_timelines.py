from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

REPO=Path(__file__).resolve().parents[2]
LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path:
    sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core

def key(src:str)->str:
    return hashlib.sha256(src.lower().encode("utf-8")).hexdigest()[:24]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--pca",type=int,default=64)
    ap.add_argument("--C",type=float,default=1.0)
    args=ap.parse_args()

    z=np.load(args.data)
    X=z["X"].astype(np.float32);y=z["y"].astype(np.int8)
    w=z["duration"].astype(float);fold=z["fold"].astype(int)
    groups=z["group"].astype(str);sources=z["source"].astype(str)
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[];t0=time.time()

    # Unique source -> (group, fold), guaranteed by album-group fold assignment.
    srcmeta={}
    for s,g,f in zip(sources,groups,fold):
        old=srcmeta.get(s)
        if old is not None and old!=(g,int(f)):
            raise RuntimeError(f"inconsistent source metadata: {s}")
        srcmeta[s]=(g,int(f))

    for of in sorted(set(fold.tolist())):
        tr=fold!=of
        ncomp=min(args.pca,int(tr.sum())-1,X.shape[1])
        pca=PCA(n_components=ncomp,svd_solver="randomized",random_state=0)
        Z=pca.fit_transform(X[tr])
        model=LogisticRegression(C=args.C,max_iter=5000,random_state=0)
        model.fit(Z,y[tr],sample_weight=w[tr])

        held=[(s,g) for s,(g,f) in srcmeta.items() if f==of]
        for i,(src,g) in enumerate(held,1):
            F,c,dur,info=core.extract_decision_features(Path(src))
            F=np.asarray(F,np.float32);c=np.asarray(c,np.float64)
            pp=model.predict_proba(pca.transform(F))[:,1].astype(np.float32)
            fp=args.out/f"{key(src)}.npz"
            np.savez_compressed(fp,centers=c,p_keep=pp,duration=np.float64(dur))
            rows.append({
                "source":src,"group":g,"fold":int(of),"file":fp.name,
                "windows":int(len(pp)),"duration_s":float(dur),
                "cache_hit":bool(info.get("cache_hit")),
                "cache_kind":info.get("cache_kind"),
                "p_min":float(pp.min()),"p_max":float(pp.max()),"p_mean":float(pp.mean()),
            })
        print(f"FOLD {of}: {len(held)} sources, total rows={len(rows)}",flush=True)

    out={
      "schema":"asmr_nextgen_p2_oof_fulltrack_timelines_v1",
      "model":{"kind":"M2D_PCA_LOGISTIC","pca":args.pca,"C":args.C},
      "sources":len(rows),"all_cache_hits":all(r["cache_hit"] for r in rows),
      "total_audio_hours":sum(r["duration_s"] for r in rows)/3600,
      "rows":rows,"elapsed_s":time.time()-t0,
    }
    (args.out/"index.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:out[k] for k in ("sources","all_cache_hits","total_audio_hours","elapsed_s")},indent=2))
if __name__=="__main__":
    main()
