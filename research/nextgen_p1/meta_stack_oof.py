from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

def read_csv(p):
    with Path(p).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def logit(p):
    p=np.clip(np.asarray(p,float),1e-6,1-1e-6)
    return np.log(p/(1-p))

def feats(a,b):
    la=logit(a);lb=logit(b)
    return np.column_stack([la,lb,la-lb,la*lb,np.abs(la-lb)])

def best_threshold(y,p,w,target_keep):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.asarray(w,float)
    order=np.argsort(-p,kind="mergesort");ys=y[order];ps=p[order];ws=w[order]
    kw=ws*(ys==1);dw=ws*(ys==0)
    ck=np.cumsum(kw);cd=np.cumsum(dw);kt=kw.sum();dt=dw.sum()
    best=None
    for k in range(len(ps)):
        if k+1<len(ps) and ps[k+1]==ps[k]:continue
        kr=ck[k]/kt if kt else 0;dr=(dt-cd[k])/dt if dt else 0
        acc=(ck[k]+dt-cd[k])/(kt+dt)
        if kr+1e-12<target_keep:continue
        key=(acc,dr,min(kr,dr))
        if best is None or key>best[0]:
            best=(key,float(ps[k]),float(kr),float(dr),float(acc))
    if best is None:
        raise RuntimeError("no threshold satisfies target keep")
    return best[1],{"accuracy":best[4],"keep_recall":best[2],"delete_recall":best[3]}

def aggregate(y,pred,score,w):
    k=y==1;d=~k;ks=w[k].sum();ds=w[d].sum()
    return {
      "duration_weighted_accuracy":float((w[k&pred].sum()+w[d&~pred].sum())/(ks+ds)),
      "keep_recall":float(w[k&pred].sum()/ks),
      "delete_recall":float(w[d&~pred].sum()/ds),
      "weighted_auc":float(roc_auc_score(y,score,sample_weight=w))
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--m2d",required=True)
    ap.add_argument("--fusion",required=True)
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    a=read_csv(args.m2d);b=read_csv(args.fusion)
    keys=("source","group","start","end","label_id","y","duration","fold")
    if len(a)!=len(b):raise RuntimeError("length mismatch")
    for i,(x,z) in enumerate(zip(a,b)):
        if any(x[k]!=z[k] for k in keys):raise RuntimeError(f"alignment {i}")
    y=np.asarray([int(x["y"]) for x in a],int)
    w=np.asarray([float(x["duration"]) for x in a],float)
    fold=np.asarray([int(x["fold"]) for x in a],int)
    pm=np.asarray([float(x["p_logistic"]) for x in a],float)
    pc=np.asarray([float(x["p_fusion_catboost"]) for x in b],float)
    X=feats(pm,pc)

    report={"schema":"asmr_nextgen_p1_meta_stack_oof_v1","models":{}}
    for C in (.01,.03,.1,.3,1.0):
      for target in (.90,.92,.94):
        name=f"logreg_C{C:g}_keep{target:.2f}"
        pred=np.zeros(len(y),bool);score=np.zeros(len(y),float);folds=[]
        for f in sorted(set(fold.tolist())):
            tr=fold!=f;te=~tr
            m=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=3000,random_state=0))
            m.fit(X[tr],y[tr],logisticregression__sample_weight=w[tr])
            ptr=m.predict_proba(X[tr])[:,1]
            pte=m.predict_proba(X[te])[:,1]
            t,mtr=best_threshold(y[tr],ptr,w[tr],target)
            pred[te]=pte>=t;score[te]=pte
            folds.append({"fold":int(f),"threshold":float(t),"train":mtr})
        report["models"][name]={**aggregate(y,pred,score,w),"folds":folds}
    ranked=sorted(report["models"].items(),key=lambda kv:(
        kv[1]["duration_weighted_accuracy"],
        kv[1]["keep_recall"],
        kv[1]["delete_recall"]),reverse=True)
    report["ranking"]=[{"name":k,**{x:v[x] for x in ("duration_weighted_accuracy","keep_recall","delete_recall","weighted_auc")}} for k,v in ranked]
    Path(args.out).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report["ranking"][:12],ensure_ascii=False,indent=2))
if __name__=="__main__":main()
