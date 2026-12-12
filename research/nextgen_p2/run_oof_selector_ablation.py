from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

REPO=Path(__file__).resolve().parents[2]
P0=REPO/"research"/"nextgen_p0"; P2=REPO/"research"/"nextgen_p2"
for q in (P0,P2):
    if str(q) not in sys.path:sys.path.insert(0,str(q))
from benchmark import load_raw_intervals,canonicalize,evaluate
from selector import SelectorConfig,multiscale_score,select_keep

LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path:sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core


def mask_to_keep(mask,centers,duration):
    mask=np.asarray(mask,dtype=bool); c=np.asarray(centers,float)
    if not len(mask): return []
    step=float(np.median(np.diff(c))) if len(c)>1 else max(float(duration),1.0)
    half=step/2
    out=[];a=None
    for i,v in enumerate(mask):
        if v and a is None:a=i
        if a is not None and ((not v) or i==len(mask)-1):
            b=i if not v else i+1
            lo=max(0.0,float(c[a]-half)); hi=min(float(duration),float(c[b-1]+half))
            if hi>lo:out.append([lo,hi])
            a=None
    return out


def score_tracks(sources,pca,model,cache):
    out={}
    for src in sorted(sources):
        if src not in cache:
            X,c,d,info=core.extract_decision_features(Path(src))
            cache[src]=(np.asarray(X,np.float32),np.asarray(c,float),float(d))
        X,c,d=cache[src]
        p=model.predict_proba(pca.transform(X))[:,1]
        out[src]=(p,c,d)
    return out


def pred_threshold(sources,scores,t,multiscale=False):
    out={}
    for src in sources:
        p,c,d=scores[src]
        if multiscale:
            u=multiscale_score(p,float(np.median(np.diff(c))) if len(c)>1 else 1.0)
            m=u>=float(t)
        else:
            m=p>=float(t)
        out[src]={"keep":mask_to_keep(m,c,d),"duration":d}
    return out


def pred_dp(sources,scores,cfg):
    out={}
    for src in sources:
        p,c,d=scores[src]
        keep,_,_=select_keep(p,c,d,cfg)
        out[src]={"keep":keep,"duration":d}
    return out


def obj(m):
    kr=float(m["keep_recall"] or 0);dr=float(m["delete_recall"] or 0)
    acc=float(m["duration_weighted_accuracy"] or 0)
    short=max(0,.90-kr)/.90+max(0,.80-dr)/.80
    return (-short,acc,min(kr,dr))


def best_threshold(train_truth,train_sources,scores,multiscale=False):
    if multiscale:
        cand=np.linspace(-2.5,2.5,81)
    else:
        cand=np.linspace(.05,.95,91)
    best=None
    for t in cand:
        m=evaluate(train_truth,pred_threshold(train_sources,scores,t,multiscale),True)
        k=obj(m)
        if best is None or k>best[0]:best=(k,float(t),m)
    return best[1],best[2]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--labels",type=Path,required=True)
    ap.add_argument("--windows",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--pca",type=int,default=64)
    args=ap.parse_args()
    _,raw=load_raw_intervals(args.labels)
    truth=[x for x in canonicalize(raw) if x.primary_eligible]
    z=np.load(args.windows)
    X=z["X"].astype(np.float32); y=z["y"].astype(np.int8); w=z["weight"].astype(float)
    folds=z["fold"].astype(np.int8); groups=z["group"].astype(str)
    all_groups=sorted({iv.group for iv in truth})
    cache={}; reports=[]; all_pred={k:{} for k in ("raw_threshold","multiscale_threshold","dp")}
    cfgs=[SelectorConfig(c,b,4.,1.,br) for c in (.5,1.,2.) for b in (-.3,0,.3,.6) for br in (1.,2.5)]
    t0=time.time()

    for fold in sorted(set(folds.tolist())):
        tr=folds!=fold
        trg=set(groups[tr].tolist()); teg={g for g in all_groups if g not in trg}
        trtruth=[iv for iv in truth if iv.group in trg]; tetruth=[iv for iv in truth if iv.group in teg]
        trs={iv.source for iv in trtruth}; tes={iv.source for iv in tetruth}
        n=min(args.pca,int(tr.sum())-1,X.shape[1])
        pca=PCA(n_components=n,svd_solver="randomized",random_state=0)
        Z=pca.fit_transform(X[tr])
        model=LogisticRegression(C=.1,max_iter=5000,random_state=0)
        model.fit(Z,y[tr],sample_weight=w[tr])
        scores=score_tracks(trs|tes,pca,model,cache)

        t_raw,m_raw=best_threshold(trtruth,trs,scores,False)
        t_ms,m_ms=best_threshold(trtruth,trs,scores,True)
        best=None
        for cfg in cfgs:
            m=evaluate(trtruth,pred_dp(trs,scores,cfg),True); k=obj(m)
            if best is None or k>best[0]:best=(k,cfg,m)
        cfg,m_dp=best[1],best[2]

        preds={
            "raw_threshold":pred_threshold(tes,scores,t_raw,False),
            "multiscale_threshold":pred_threshold(tes,scores,t_ms,True),
            "dp":pred_dp(tes,scores,cfg),
        }
        rec={"fold":int(fold),"test_groups":sorted(teg),
             "train_choice":{"raw_threshold":t_raw,"multiscale_threshold":t_ms,"dp":cfg.__dict__},
             "train":{"raw_threshold":m_raw,"multiscale_threshold":m_ms,"dp":m_dp},
             "test":{}}
        for name,pred in preds.items():
            all_pred[name].update(pred)
            rec["test"][name]=evaluate(tetruth,pred,True)
        reports.append(rec);print(json.dumps(rec,ensure_ascii=False),flush=True)

    overall={name:evaluate(truth,pred,True) for name,pred in all_pred.items()}
    report={"schema":"asmr_nextgen_p2_ablation_v1","overall":overall,"folds":reports,"elapsed_s":time.time()-t0}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(overall,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
