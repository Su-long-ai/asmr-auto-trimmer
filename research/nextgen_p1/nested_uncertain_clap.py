from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ALPHAS=np.linspace(0,1,21)

def logit(p):
    p=np.clip(np.asarray(p,float),1e-6,1-1e-6)
    return np.log(p/(1-p))
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-40,40)))

def met(y,pred,w):
    y=np.asarray(y,int);pred=np.asarray(pred,bool);w=np.asarray(w,float)
    k=y==1;d=~k;ks=w[k].sum();ds=w[d].sum()
    return {"accuracy":float((w[k&pred].sum()+w[d&~pred].sum())/(ks+ds)),
            "keep_recall":float(w[k&pred].sum()/ks),
            "delete_recall":float(w[d&~pred].sum()/ds)}

def choose_threshold(y,p,w,keep_min=.90,delete_min=.80):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.asarray(w,float)
    order=np.argsort(-p,kind="mergesort");ys=y[order];ps=p[order];ws=w[order]
    kw=ws*(ys==1);dw=ws*(ys==0);ck=np.cumsum(kw);cd=np.cumsum(dw)
    kt=kw.sum();dt=dw.sum();strict=[];relaxed=[]
    for i in range(len(ps)):
        if i+1<len(ps) and ps[i+1]==ps[i]:continue
        kr=float(ck[i]/kt);dr=float((dt-cd[i])/dt);acc=float((ck[i]+dt-cd[i])/(kt+dt))
        if kr>=keep_min:
            rec=(acc,dr,float(ps[i]),{"accuracy":acc,"keep_recall":kr,"delete_recall":dr})
            relaxed.append(rec)
            if dr>=delete_min:strict.append(rec)
    pool=strict or relaxed
    if not pool:return None
    z=max(pool,key=lambda x:(x[0],x[1]))
    return z[2],z[3],bool(strict)

def corrected(base,idx,clap,alpha,mode):
    q=np.asarray(base,float).copy()
    b=q[idx]
    if mode=="prob":q[idx]=alpha*b+(1-alpha)*clap
    else:q[idx]=sigmoid(alpha*logit(b)+(1-alpha)*logit(clap))
    return q

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--clap",type=Path,required=True)
    ap.add_argument("--windows",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    c=np.load(args.clap,allow_pickle=False);wz=np.load(args.windows,allow_pickle=False)
    idx=c["indices"].astype(int);base=c["p_base"].astype(float)
    y=wz["y"].astype(int);w=wz["weight"].astype(float);fold=wz["fold"].astype(int)
    models={"logistic":c["p_clap_logistic"].astype(float),"catboost":c["p_clap_catboost"].astype(float)}
    candidates=[]
    for name,cp in models.items():
      for mode in ("prob","logit"):
       for alpha in ALPHAS:
        q=corrected(base,idx,cp,float(alpha),mode)
        candidates.append((name,mode,float(alpha),q))

    pred=np.zeros(len(y),bool);score=np.zeros(len(y),float);choices=[]
    for f in sorted(set(fold.tolist())):
        tr=fold!=f;te=~tr;opts=[]
        for name,mode,alpha,q in candidates:
            z=choose_threshold(y[tr],q[tr],w[tr])
            if z is None:continue
            th,m,strict=z
            rec=(bool(strict),m["accuracy"],m["delete_recall"],name,mode,alpha,th,m,q)
            opts.append(rec)
        # Prefer satisfying 90/80 on train, then accuracy.
        best=max(opts,key=lambda z:(z[0],z[1],z[2]))
        strict,_,_,name,mode,alpha,th,m,q=best
        pred[te]=q[te]>=th;score[te]=q[te]
        choices.append({"fold":int(f),"model":name,"mode":mode,"alpha_base":alpha,
                        "threshold":th,"strict_train":strict,"train":m,"heldout":met(y[te],pred[te],w[te])})
        print("FOLD",f,json.dumps(choices[-1],ensure_ascii=False),flush=True)

    outm=met(y,pred,w);outm["auc"]=float(roc_auc_score(y,score,sample_weight=w))
    # Base nested selector using same procedure but no CLAP, fair reference.
    bpred=np.zeros(len(y),bool);bscore=base.copy();bchoices=[]
    for f in sorted(set(fold.tolist())):
        tr=fold!=f;te=~tr
        th,m,strict=choose_threshold(y[tr],base[tr],w[tr])
        bpred[te]=base[te]>=th
        bchoices.append({"fold":int(f),"threshold":th,"strict_train":strict,"train":m,
                         "heldout":met(y[te],bpred[te],w[te])})
    bm=met(y,bpred,w);bm["auc"]=float(roc_auc_score(y,base,sample_weight=w))
    report={"schema":"asmr_nextgen_p1_nested_uncertain_clap_v1",
            "clap_corrected":outm,"base_reference":bm,
            "delta":{k:outm[k]-bm[k] for k in ("accuracy","keep_recall","delete_recall","auc")},
            "choices":choices,"base_choices":bchoices}
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print("SUMMARY",json.dumps(report,ensure_ascii=False,indent=2),flush=True)
if __name__=="__main__":main()
