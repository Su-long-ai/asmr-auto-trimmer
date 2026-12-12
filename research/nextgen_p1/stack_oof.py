from __future__ import annotations
import argparse,csv,json,math
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

def read_csv(p:Path):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def metric(y,p,w,t):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.asarray(w,float)
    q=p>=t; k=y==1; d=~k
    ks=w[k].sum(); ds=w[d].sum()
    kr=w[k&q].sum()/ks if ks else 0
    dr=w[d&~q].sum()/ds if ds else 0
    return {
        "accuracy":float((w[k&q].sum()+w[d&~q].sum())/(ks+ds)),
        "keep_recall":float(kr),"delete_recall":float(dr),
        "min_recall":float(min(kr,dr))
    }

def blend(a,b,alpha,mode):
    a=np.clip(a,1e-6,1-1e-6);b=np.clip(b,1e-6,1-1e-6)
    if mode=="prob":
        return alpha*a+(1-alpha)*b
    la=np.log(a/(1-a));lb=np.log(b/(1-b))
    z=alpha*la+(1-alpha)*lb
    return 1/(1+np.exp(-np.clip(z,-40,40)))

def best_threshold_fast(y,p,w,target_keep):
    y=np.asarray(y,int); p=np.asarray(p,float); w=np.asarray(w,float)
    order=np.argsort(-p,kind="mergesort")
    ys=y[order]; ps=p[order]; ws=w[order]
    keep_w=ws*(ys==1); del_w=ws*(ys==0)
    ck=np.cumsum(keep_w); cd=np.cumsum(del_w)
    kt=float(keep_w.sum()); dt=float(del_w.sum())
    # k=-1 means predict all DELETE; k>=0 keeps prefix 0..k.
    candidates=[]
    candidates.append((1.0+float(ps[0]) if len(ps) else 1.0,0.0,1.0,dt/(kt+dt) if kt+dt else 0.0))
    for k in range(len(ps)):
        if k+1<len(ps) and ps[k+1]==ps[k]:
            continue
        kr=float(ck[k]/kt) if kt else 0.0
        dr=float((dt-cd[k])/dt) if dt else 0.0
        acc=float((ck[k]+dt-cd[k])/(kt+dt)) if kt+dt else 0.0
        candidates.append((float(ps[k]),kr,dr,acc))
    feasible=[x for x in candidates if x[1]+1e-12>=target_keep]
    if feasible:
        t,kr,dr,acc=max(feasible,key=lambda x:(x[3],x[2],min(x[1],x[2])))
    else:
        t,kr,dr,acc=max(candidates,key=lambda x:(min(x[1],x[2]),x[3]))
    return t,{"accuracy":acc,"keep_recall":kr,"delete_recall":dr,"min_recall":min(kr,dr)}

def choose(y,a,b,w,target_keep,mode):
    best=None
    for alpha in np.linspace(0,1,41):
        p=blend(a,b,float(alpha),mode)
        t,m=best_threshold_fast(y,p,w,target_keep)
        key=(m["accuracy"],m["delete_recall"],m["min_recall"])
        if best is None or key>best[0]:
            best=(key,float(alpha),float(t),m)
    return best[1:]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--m2d",type=Path,required=True)
    ap.add_argument("--fusion",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    a=read_csv(args.m2d);b=read_csv(args.fusion)
    if len(a)!=len(b):raise SystemExit("row count mismatch")
    keys=("source","group","start","end","label_id","y","duration","fold")
    for i,(x,z) in enumerate(zip(a,b)):
        if any(x[k]!=z[k] for k in keys):
            raise SystemExit(f"alignment mismatch row {i}")
    y=np.array([int(x["y"]) for x in a]);w=np.array([float(x["duration"]) for x in a])
    fold=np.array([int(x["fold"]) for x in a])
    p_m=np.array([float(x["p_logistic"]) for x in a])
    p_c=np.array([float(x["p_fusion_catboost"]) for x in b])
    results={}
    for mode in ("prob","logit"):
      for target in (.88,.90,.92,.94):
        name=f"{mode}_keep{target:.2f}"
        pred=np.zeros(len(y),bool);score=np.zeros(len(y),float)
        choices=[]
        for f in sorted(set(fold.tolist())):
            tr=fold!=f;te=~tr
            alpha,t,mtr=choose(y[tr],p_m[tr],p_c[tr],w[tr],target,mode)
            pt=blend(p_m[te],p_c[te],alpha,mode)
            pred[te]=pt>=t;score[te]=pt
            choices.append({"fold":int(f),"alpha_m2d":alpha,"threshold":t,"train":mtr})
        k=y==1;d=~k;ks=w[k].sum();ds=w[d].sum()
        out={
            "duration_weighted_accuracy":float((w[k&pred].sum()+w[d&~pred].sum())/(ks+ds)),
            "keep_recall":float(w[k&pred].sum()/ks),
            "delete_recall":float(w[d&~pred].sum()/ds),
            "weighted_auc":float(roc_auc_score(y,score,sample_weight=w)),
            "choices":choices,
        }
        results[name]=out
    # also screen fixed-alpha OOF Pareto, clearly marked non-nested screen.
    screen=[]
    for mode in ("prob","logit"):
      for alpha in np.linspace(0,1,21):
        p=blend(p_m,p_c,float(alpha),mode)
        for t in np.quantile(p,np.linspace(.02,.98,97)):
            m=metric(y,p,w,float(t))
            screen.append({"mode":mode,"alpha_m2d":float(alpha),"threshold":float(t),**m})
    screen.sort(key=lambda x:(x["accuracy"],x["keep_recall"],x["delete_recall"]),reverse=True)
    report={"schema":"asmr_nextgen_p1_oof_stack_v1","nested":results,
            "screen_top_accuracy":screen[:30],
            "screen_keep90":[x for x in screen if x["keep_recall"]>=.90][:30]}
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(results,ensure_ascii=False,indent=2))
    print("TOP_KEEP90",json.dumps(report["screen_keep90"][:10],ensure_ascii=False,indent=2))
if __name__=="__main__":main()
