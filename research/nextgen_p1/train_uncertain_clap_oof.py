from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier

OLD=Path(r"D:\cpod\speech_vad_eval\stereo_clap_v4_textonly_pre_v31_train_cache_v1.npz")

def logit(p):
    p=np.clip(np.asarray(p,float),1e-6,1-1e-6)
    return np.log(p/(1-p))

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-40,40)))

def metrics(y,p,w,t=.5):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.asarray(w,float)
    q=p>=t;k=y==1;d=~k;ks=w[k].sum();ds=w[d].sum()
    return {
      "accuracy":float((w[k&q].sum()+w[d&~q].sum())/(ks+ds)),
      "keep_recall":float(w[k&q].sum()/ks),
      "delete_recall":float(w[d&~q].sum()/ds),
      "auc":float(roc_auc_score(y,p,sample_weight=w)),
    }

def best_screen(y,p,w,keep_min=.90,delete_min=.80):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.asarray(w,float)
    order=np.argsort(-p,kind="mergesort")
    ys=y[order];ps=p[order];ws=w[order]
    kw=ws*(ys==1);dw=ws*(ys==0)
    ck=np.cumsum(kw);cd=np.cumsum(dw)
    kt=float(kw.sum());dt=float(dw.sum());best=None
    for i in range(len(ps)):
        if i+1<len(ps) and ps[i+1]==ps[i]:
            continue
        kr=float(ck[i]/kt) if kt else 0.0
        dr=float((dt-cd[i])/dt) if dt else 0.0
        if kr<keep_min or dr<delete_min:
            continue
        acc=float((ck[i]+dt-cd[i])/(kt+dt))
        rec=(acc,dr,float(ps[i]),kr)
        if best is None or rec[:2]>best[:2]:
            best=rec
    if best is None:
        return None
    acc,dr,t,kr=best
    return {"threshold":t,"accuracy":acc,"keep_recall":kr,"delete_recall":dr,
            "auc":float(roc_auc_score(y,p,sample_weight=w))}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--uncertain",type=Path,required=True)
    ap.add_argument("--window-oof",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()

    u=np.load(args.uncertain,allow_pickle=False)
    old=np.load(OLD,allow_pickle=False)
    Xtr_all=old["X"].astype(np.float32)
    ytr_all=old["labels"].astype(np.int8)
    gtr_all=old["groups"].astype(str)

    X=u["X"].astype(np.float32);y=u["y"].astype(np.int8);w=u["weight"].astype(float)
    fold=u["fold"].astype(int);group=u["group"].astype(str);base=u["p_base"].astype(float)
    n=len(y)
    preds={k:np.full(n,np.nan,float) for k in ("logistic","catboost")}
    fold_info=[]
    for f in sorted(set(fold.tolist())):
        te=fold==f
        held_groups=sorted(set(group[te].tolist()))
        tr=~np.isin(gtr_all,held_groups)
        if len(set(ytr_all[tr].tolist()))<2:raise RuntimeError("single-class old train")
        lr=make_pipeline(StandardScaler(),LogisticRegression(C=.1,class_weight="balanced",max_iter=5000,random_state=0))
        lr.fit(Xtr_all[tr],ytr_all[tr])
        preds["logistic"][te]=lr.predict_proba(X[te])[:,1]

        cb=CatBoostClassifier(iterations=400,depth=5,learning_rate=.035,l2_leaf_reg=8,
             loss_function="Logloss",random_seed=0,verbose=False,allow_writing_files=False,thread_count=-1,
             auto_class_weights="Balanced")
        cb.fit(Xtr_all[tr],ytr_all[tr])
        preds["catboost"][te]=cb.predict_proba(X[te])[:,1]
        fold_info.append({"fold":int(f),"held_groups":held_groups,"train_old_rows":int(tr.sum()),"test_rows":int(te.sum())})
        print("FOLD",f,"held",held_groups,"test",int(te.sum()),flush=True)

    uncertain_metrics={"base":metrics(y,base,w)}
    for name,p in preds.items():
        uncertain_metrics[name]=metrics(y,p,w)

    # Whole-window OOF: only replace/correct the uncertain windows; all others retain base M2D.
    rows=list(csv.DictReader(args.window_oof.open(encoding="utf-8-sig")))
    full_y=np.asarray([int(r["y"]) for r in rows],int)
    full_w=np.asarray([float(r["weight"]) for r in rows],float)
    full_base=np.asarray([float(r["p_multi_lr"]) for r in rows],float)
    idx=u["indices"].astype(int)
    if not np.array_equal(full_y[idx],y):raise RuntimeError("uncertain index alignment")

    candidates={}
    for name,cp in preds.items():
        for mode in ("prob","logit"):
            for alpha in np.linspace(0,1,21):
                q=full_base.copy()
                if mode=="prob":
                    q[idx]=alpha*base+(1-alpha)*cp
                else:
                    q[idx]=sigmoid(alpha*logit(base)+(1-alpha)*logit(cp))
                key=f"{name}_{mode}_base{alpha:.2f}"
                candidates[key]={"fixed05":metrics(full_y,q,full_w,.5),
                                 "screen":best_screen(full_y,q,full_w),
                                 "p":q}

    ranked=[]
    for name,d in candidates.items():
        s=d["screen"]
        if s is not None:ranked.append({"name":name,**s})
    ranked.sort(key=lambda r:(r["accuracy"],r["delete_recall"]),reverse=True)

    # Also preserve best raw-accuracy candidates even if 90/80 is not met.
    fixed=sorted(
      [{"name":k,**v["fixed05"]} for k,v in candidates.items()],
      key=lambda r:r["accuracy"],reverse=True
    )[:20]

    report={
      "schema":"asmr_nextgen_p1_uncertain_clap_oof_v1",
      "uncertain_rows":n,"uncertain_metrics":uncertain_metrics,
      "folds":fold_info,"screen_90_80":ranked[:50],"fixed05_top":fixed,
    }
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(args.out.with_suffix(".npz"),
      indices=idx,y=full_y,weight=full_w,p_base=full_base,
      p_clap_logistic=preds["logistic"],p_clap_catboost=preds["catboost"])
    print("UNCERTAIN",json.dumps(uncertain_metrics,indent=2),flush=True)
    print("SCREEN",json.dumps(ranked[:12],indent=2),flush=True)
    print("FIXED",json.dumps(fixed[:8],indent=2),flush=True)

if __name__=="__main__":main()
