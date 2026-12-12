from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

OLD=Path(r"D:\cpod\speech_vad_eval\stereo_clap_v4_textonly_pre_v31_train_cache_v1.npz")

def sym(L,R):
    L=np.asarray(L,np.float32);R=np.asarray(R,np.float32)
    return np.concatenate([(L+R)*.5,np.abs(L-R),L*R],axis=1)

def metrics(y,p,w,t=.5):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.asarray(w,float);q=p>=t
    k=y==1;d=~k;ks=w[k].sum();ds=w[d].sum()
    return {"accuracy":float((w[k&q].sum()+w[d&~q].sum())/(ks+ds)),
            "keep_recall":float(w[k&q].sum()/ks),"delete_recall":float(w[d&~q].sum()/ds),
            "auc":float(roc_auc_score(y,p,sample_weight=w))}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--uncertain",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    old=np.load(OLD,allow_pickle=False);u=np.load(args.uncertain,allow_pickle=False)
    X0=sym(old["left"],old["right"]);y0=old["labels"].astype(int);g0=old["groups"].astype(str)
    X=sym(u["left"],u["right"]);y=u["y"].astype(int);w=u["weight"].astype(float);g=u["group"].astype(str);fold=u["fold"].astype(int)
    pred=np.full(len(y),np.nan)
    info=[]
    for f in sorted(set(fold.tolist())):
        te=fold==f;held=sorted(set(g[te].tolist()));tr=~np.isin(g0,held)
        ncomp=min(96,int(tr.sum())-1,X0.shape[1])
        pca=PCA(n_components=ncomp,svd_solver="randomized",random_state=0)
        A=pca.fit_transform(X0[tr]);B=pca.transform(X[te])
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,class_weight="balanced",max_iter=5000,random_state=0))
        m.fit(A,y0[tr]);pred[te]=m.predict_proba(B)[:,1]
        info.append({"fold":int(f),"held":held,"train":int(tr.sum()),"test":int(te.sum())})
        print("FOLD",f,"test",int(te.sum()),flush=True)
    out={"schema":"asmr_nextgen_raw_stereo_clap_oof_v1","metrics":metrics(y,pred,w),"folds":info}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(args.out.with_suffix(".npz"),p=pred,indices=u["indices"],y=y,weight=w,fold=fold,p_base=u["p_base"])
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
