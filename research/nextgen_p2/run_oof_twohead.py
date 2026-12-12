from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from scipy.ndimage import convolve1d

REPO=Path(__file__).resolve().parents[2]
P0=REPO/"research"/"nextgen_p0"; P2=REPO/"research"/"nextgen_p2"
for q in (P0,P2):
    if str(q) not in sys.path:sys.path.insert(0,str(q))
from benchmark import load_raw_intervals,canonicalize,evaluate
from selector import SelectorConfig,select_keep

LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path:sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core


def logit(p):
    p=np.clip(np.asarray(p,float),1e-5,1-1e-5)
    return np.log(p/(1-p))


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(np.asarray(x,float),-40,40)))


def relative(x):
    x=np.asarray(x,float); med=float(np.median(x))
    q25,q75=np.quantile(x,[.25,.75])
    return (x-med)/max(float(q75-q25),.5)


def pool_raw_unit(X,c,duration,window=12.0):
    """Exact fixed-stride overlap pooling used by the 12s training dataset.

    Decision windows are 2s with ~1s stride. The overlap weights against a
    centered 12s content window are therefore a short symmetric kernel.
    Scaling by the weight sum is unnecessary before L2 normalization.
    """
    X=np.asarray(X,np.float32);c=np.asarray(c,float)
    if len(c)<=1:
        out=X.copy()
    else:
        step=float(np.median(np.diff(c)))
        half_dec=float(core.POOL_S)/2
        half=float(window)/2
        radius=max(0,int(np.ceil((half+half_dec)/max(step,1e-9))))
        offs=np.arange(-radius,radius+1,dtype=float)*step
        weights=np.maximum(
            0.0,
            np.minimum(half_dec, half-offs) - np.maximum(-half_dec, -half-offs)
        ).astype(np.float32)
        # More directly: overlap of [off-half_dec,off+half_dec] with [-half,half].
        weights=np.asarray([
            max(0.0,min(x+half_dec,half)-max(x-half_dec,-half))
            for x in offs
        ],dtype=np.float32)
        nz=np.flatnonzero(weights>1e-7)
        weights=weights[nz[0]:nz[-1]+1] if len(nz) else np.asarray([1.0],np.float32)
        out=convolve1d(X,weights,axis=0,mode="constant",cval=0.0)
        # Exact edge correction: content windows are clipped to [0,duration],
        # so the first/last few rows have slightly different overlap weights.
        edge=min(radius+1,len(c))
        for i in list(range(edge))+list(range(max(edge,len(c)-edge),len(c))):
            mid=float(c[i]); a=max(0.0,mid-half); b=min(float(duration),mid+half)
            ov=np.maximum(
                0.0,
                np.minimum(c+half_dec,b)-np.maximum(c-half_dec,a)
            )
            ix=np.flatnonzero(ov>0)
            if len(ix):
                out[i]=np.average(X[ix],axis=0,weights=ov[ix])
    norm=np.linalg.norm(out,axis=1,keepdims=True)
    return (out/np.maximum(norm,1e-9)).astype(np.float32)


def objective(m):
    acc=float(m["duration_weighted_accuracy"] or 0)
    kr=float(m["keep_recall"] or 0);dr=float(m["delete_recall"] or 0)
    short=max(0,.90-kr)/.90+max(0,.80-dr)/.80
    return (-short,acc,min(kr,dr),kr)


def make_pred(sources,scores,cfg,alpha,lam):
    out={}
    for src in sorted(sources):
        l2,r2,l12,c,d=scores[src]
        utility=l2+float(alpha)*r2+float(lam)*l12
        p=sigmoid(utility)
        keep,_,_=select_keep(p,c,d,cfg,apply_multiscale=False)
        out[src]={"keep":keep,"duration":float(d)}
    return out


def fit_head(X,y,w,mask,pca_dim,C=.1):
    n=min(int(pca_dim),int(mask.sum())-1,X.shape[1])
    pca=PCA(n_components=n,svd_solver="randomized",random_state=0)
    Z=pca.fit_transform(X[mask])
    model=LogisticRegression(C=C,max_iter=5000,random_state=0)
    model.fit(Z,y[mask],sample_weight=w[mask])
    return pca,model


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--labels",type=Path,required=True)
    ap.add_argument("--local",type=Path,required=True)
    ap.add_argument("--content",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--pca",type=int,default=64)
    args=ap.parse_args()

    _,raw=load_raw_intervals(args.labels)
    truth=[x for x in canonicalize(raw) if x.primary_eligible]
    z2=np.load(args.local); z12=np.load(args.content)
    X2=z2["X"].astype(np.float32); y2=z2["y"].astype(np.int8)
    w2=z2["weight"].astype(float); f2=z2["fold"].astype(np.int8); g2=z2["group"].astype(str)
    X12=z12["X"].astype(np.float32);y12=z12["y"].astype(np.int8)
    w12=z12["weight"].astype(float);f12=z12["fold"].astype(np.int8)

    cfgs=[SelectorConfig(c,b,4.,1.,br)
          for c in (.5,1.,2.) for b in (-.3,0,.3,.6) for br in (1.,2.5)]
    alphas=(0.0,.25,.5)
    lambdas=(0.0,.25,.5,.75,1.0)

    cache={};content_cache={};all_pred={};reports=[];t0=time.time()
    all_groups=sorted({iv.group for iv in truth})

    for fold in sorted(set(f2.tolist())):
        tr2=f2!=fold;tr12=f12!=fold
        train_groups=set(g2[tr2].tolist())
        test_groups={g for g in all_groups if g not in train_groups}
        train_truth=[iv for iv in truth if iv.group in train_groups]
        test_truth=[iv for iv in truth if iv.group in test_groups]
        trs={iv.source for iv in train_truth};tes={iv.source for iv in test_truth}

        p2,m2=fit_head(X2,y2,w2,tr2,args.pca,.1)
        p12,m12=fit_head(X12,y12,w12,tr12,args.pca,.1)

        scores={}
        for src in sorted(trs|tes):
            if src not in cache:
                X,c,d,info=core.extract_decision_features(Path(src))
                cache[src]=(np.asarray(X,np.float32),np.asarray(c,float),float(d))
            X,c,d=cache[src]
            Z2=p2.transform(X)
            prob2=m2.predict_proba(Z2)[:,1]
            l2=logit(prob2)
            if src not in content_cache:
                content_cache[src]=pool_raw_unit(X,c,d,12.0).astype(np.float16)
            pooled12=np.asarray(content_cache[src],np.float32)
            prob12=m12.predict_proba(p12.transform(pooled12))[:,1]
            scores[src]=(l2,relative(l2),logit(prob12),c,d)

        best=None
        for alpha in alphas:
            for lam in lambdas:
                for cfg in cfgs:
                    pred=make_pred(trs,scores,cfg,alpha,lam)
                    m=evaluate(train_truth,pred,True);key=objective(m)
                    if best is None or key>best[0]:
                        best=(key,alpha,lam,cfg,m)
        _,alpha,lam,cfg,train_metric=best
        pred=make_pred(tes,scores,cfg,alpha,lam)
        test_metric=evaluate(test_truth,pred,True)
        all_pred.update(pred)
        rec={"fold":int(fold),"test_groups":sorted(test_groups),
             "alpha_relative":float(alpha),"lambda_content12":float(lam),
             "selected_config":cfg.__dict__,
             "train_metric":train_metric,"test_metric":test_metric}
        reports.append(rec);print(json.dumps(rec,ensure_ascii=False),flush=True)

    overall=evaluate(truth,all_pred,True)
    report={"schema":"asmr_nextgen_p2_twohead_oof_v1",
            "heads":["2s_local_absolute_and_relative","12s_content"],
            "continuity":"DP only; no learned 30-60s classifier",
            "parameter_selection":"outer-training-albums-only",
            "overall":overall,"folds":reports,"elapsed_s":time.time()-t0}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    args.out.with_name(args.out.stem+"_predictions.json").write_text(
        json.dumps({"sources":all_pred},ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(overall,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
