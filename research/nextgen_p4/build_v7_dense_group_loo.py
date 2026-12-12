from __future__ import annotations
import argparse,hashlib,json,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path:sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core

SPANS=(2.0,6.0,12.0,24.0)

def unit_rows(x):
    x=np.asarray(x,np.float32)
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)

def unit(v):
    v=np.asarray(v,np.float32).reshape(-1)
    return v/max(float(np.linalg.norm(v)),1e-9)

def pooled_one(X,c,a,b):
    half=float(core.POOL_S)/2.0
    ov=np.maximum(0.0,np.minimum(c+half,b)-np.maximum(c-half,a))
    ix=np.flatnonzero(ov>0)
    if not len(ix):
        return unit(X[int(np.argmin(np.abs(c-(a+b)/2)))])
    return unit(np.average(X[ix],axis=0,weights=ov[ix]))

def dense_pooled(X,c,d,span):
    if abs(span-float(core.POOL_S))<1e-6:
        return unit_rows(X).astype(np.float32)
    half=float(span)/2.0
    out=np.empty_like(X,dtype=np.float32)
    for i,mid in enumerate(c):
        a=max(0.0,float(mid-half));b=min(float(d),float(mid+half))
        out[i]=pooled_one(X,c,a,b)
    return out

def expand(rows):
    seg=[]
    for r in rows:
        base={"id":r["id"],"group":r.get("group",""),"source":r["source"],"round":r.get("round","")}
        if r["kind"] in ("KEEP","DELETE"):
            a,b=float(r["start_s"]),float(r["end_s"])
            if b>a:seg.append({**base,"label":1 if r["kind"]=="KEEP" else 0,"start":a,"end":b})
        elif r["kind"]=="PARTIAL_KEEP":
            for a,b in r.get("resolved_original_keep",[]):
                a,b=float(a),float(b)
                if b>a:seg.append({**base,"label":1,"start":a,"end":b})
            for a,b in r.get("resolved_original_delete",[]):
                a,b=float(a),float(b)
                if b-a>=.2:seg.append({**base,"label":0,"start":a,"end":b})
    return seg

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--truth",type=Path,required=True)
    ap.add_argument("--out-dir",type=Path,required=True)
    args=ap.parse_args();t0=time.time()
    truth=json.loads(args.truth.read_text(encoding="utf-8-sig"))
    seg=expand(truth["rows"])
    cache={}
    def source(src):
        if src not in cache:
            X,c,d,t=core.extract_decision_features(Path(src))
            cache[src]=(np.asarray(X,np.float32),np.asarray(c,float),float(d),t)
        return cache[src]
    def interval_feat(r):
        X,c,d,t=source(r["source"])
        return pooled_one(X,c,float(r["start"]),float(r["end"]))

    Xseg=np.stack([interval_feat(r) for r in seg]).astype(np.float32)
    y=np.asarray([r["label"] for r in seg],int)
    g=np.asarray([r["group"] for r in seg])
    by_group=defaultdict(list)
    for src in sorted(set(r["source"] for r in seg)):
        gg=next(r["group"] for r in seg if r["source"]==src)
        by_group[gg].append(src)

    args.out_dir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for hold in sorted(by_group):
        tr=g!=hold
        m=make_pipeline(
          StandardScaler(),
          LogisticRegression(C=.05,class_weight="balanced",max_iter=5000,random_state=0)
        )
        m.fit(Xseg[tr],y[tr])
        for src in by_group[hold]:
            X,c,d,t=source(src)
            payload={"centers":c.astype(np.float64),"duration":np.asarray(d,np.float64)}
            for span in SPANS:
                A=dense_pooled(X,c,d,span)
                payload[f"p{int(span)}"]=m.predict_proba(A)[:,1].astype(np.float32)
            key=hashlib.sha256(src.encode("utf-8")).hexdigest()[:20]
            fp=args.out_dir/f"{key}.npz"
            np.savez_compressed(fp,**payload)
            rows.append({
              "source":src,"group":hold,"file":fp.name,
              "windows":len(c),"duration":d,
              "feature_cache_hit":bool(t.get("cache_hit")),
            })
        print("group",hold,"sources",len(by_group[hold]),"done",flush=True)
    out={
      "schema":"asmr_nextgen_v7_dense_group_loo_v1",
      "authority":"STRICT_ALBUM_GROUP_OOF_DENSE_RUNTIME_FEATURES",
      "truth_rows":len(truth["rows"]),"segments":len(seg),
      "groups":len(by_group),"sources":len(rows),
      "spans_s":list(SPANS),
      "feature_cache_hits":sum(r["feature_cache_hit"] for r in rows),
      "elapsed_s":time.time()-t0,
      "rows":rows,
    }
    (args.out_dir/"index.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in out.items() if k!="rows"},ensure_ascii=False,indent=2))

if __name__=="__main__":main()
