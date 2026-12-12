from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score

LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path:sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core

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

def unit(v):
    v=np.asarray(v,np.float32).reshape(-1)
    return v/max(float(np.linalg.norm(v)),1e-9)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--truth",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--C",type=float,default=.05)
    args=ap.parse_args()
    truth=json.loads(args.truth.read_text(encoding="utf-8-sig"))
    seg=expand(truth["rows"]);t0=time.time()
    cache={};feats=[]
    for i,s in enumerate(seg,1):
        src=s["source"]
        if src not in cache:
            X,c,d,info=core.extract_decision_features(Path(src))
            cache[src]=(np.asarray(X,np.float32),np.asarray(c,float),bool(info.get("cache_hit")))
        X,c,_=cache[src]
        ov=np.maximum(0,np.minimum(c+core.POOL_S/2,s["end"])-np.maximum(c-core.POOL_S/2,s["start"]))
        if ov.max()<=0:
            v=X[int(np.argmin(np.abs(c-(s["start"]+s["end"])/2)))].copy()
        else:
            ix=np.flatnonzero(ov>0);v=unit(np.average(X[ix],axis=0,weights=ov[ix]))
        feats.append(v)
        if i%100==0 or i==len(seg):print("FEATURE",i,"/",len(seg),"elapsed",round(time.time()-t0,2),flush=True)
    X=np.stack(feats);y=np.asarray([s["label"] for s in seg],int);g=np.asarray([s["group"] for s in seg])
    p=np.full(len(seg),np.nan,float);folds=[]
    for hold in sorted(set(g.tolist())):
        te=g==hold;tr=~te
        if len(set(y[tr].tolist()))<2:continue
        m=make_pipeline(StandardScaler(),LogisticRegression(C=args.C,class_weight="balanced",max_iter=5000,random_state=0))
        m.fit(X[tr],y[tr]);p[te]=m.predict_proba(X[te])[:,1]
        folds.append({"group":hold,"train":int(tr.sum()),"test":int(te.sum())})
    valid=np.isfinite(p);z=p[valid]>=.5;yy=y[valid]
    summary={"n":int(valid.sum()),"positive":int(yy.sum()),"negative":int((1-yy).sum()),
      "auc":float(roc_auc_score(yy,p[valid])),"ap":float(average_precision_score(yy,p[valid])),
      "balanced_accuracy":float(balanced_accuracy_score(yy,z)),
      "accuracy":float(np.mean(z==(yy==1))),
      "keep_recall":float(np.mean(z[yy==1])),"delete_recall":float(np.mean(~z[yy==0]))}
    rows=[]
    for s,pp in zip(seg,p):
        rows.append({**s,"p_v7":float(pp),"predicted_keep":bool(pp>=.5)})
    out={"schema":"asmr_nextgen_v7_group_loo_current_v1","authority":"STRICT_LEAVE_ONE_ALBUM_GROUP_OUT",
      "truth_rows":len(truth["rows"]),"segments":len(seg),"groups":len(folds),"C":args.C,
      "all_feature_cache_hits":all(v[2] for v in cache.values()),"summary":summary,"folds":folds,
      "rows":rows,"elapsed_s":time.time()-t0}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print("SUMMARY",json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    print("CACHE",out["all_feature_cache_hits"],"sources",len(cache),"elapsed",round(out["elapsed_s"],2),flush=True)
if __name__=="__main__":main()
