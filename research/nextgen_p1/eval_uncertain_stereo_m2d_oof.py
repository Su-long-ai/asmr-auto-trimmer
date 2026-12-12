from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT=Path(r"D:\cpod\speech_vad_eval")
OLD=ROOT/"stereo_m2d_pair_features_v1.npz"
REPORT=Path(r"D:\ASMR\_CURRENT_ASMR_PROJECT\metadata\stereo_pair_preference_head_v3_textonly_ablation.json")

def rms3(samples):
    out=[]
    for s in samples:
        l=np.log10(float(s["left_rms"])+1e-8);r=np.log10(float(s["right_rms"])+1e-8)
        out.append([l,r,abs(l-r)])
    return np.asarray(out,np.float32)

def features(L,R,rms):
    L=np.asarray(L,np.float32);R=np.asarray(R,np.float32)
    mean=(L+R)*.5;diff=np.abs(L-R)
    return np.concatenate([mean,diff,np.asarray(rms,np.float32)],axis=1).astype(np.float32)

def metrics(y,p,w,t=.5):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.asarray(w,float);q=p>=t
    k=y==1;d=~k;ks=w[k].sum();ds=w[d].sum()
    return {"accuracy":float((w[k&q].sum()+w[d&~q].sum())/(ks+ds)),
            "keep_recall":float(w[k&q].sum()/ks),
            "delete_recall":float(w[d&~q].sum()/ds),
            "auc":float(roc_auc_score(y,p,sample_weight=w))}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--stereo",type=Path,required=True)
    ap.add_argument("--uncertain-base",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    old=np.load(OLD,allow_pickle=False)
    rep=json.loads(REPORT.read_text(encoding="utf-8"))
    samples=rep["samples"]
    if len(samples)!=len(old["labels"]):raise RuntimeError("old report/cache mismatch")
    X0=features(old["left"],old["right"],rms3(samples))
    y0=old["labels"].astype(int);g0=old["groups"].astype(str)

    st=np.load(args.stereo,allow_pickle=False)
    ub=np.load(args.uncertain_base,allow_pickle=False)
    if not np.array_equal(st["indices"],ub["indices"]):raise RuntimeError("uncertain index mismatch")
    X=features(st["L"],st["R"],ub["rms3"])
    y=st["y"].astype(int);w=st["weight"].astype(float);g=st["group"].astype(str);fold=st["fold"].astype(int)
    pred=np.full(len(y),np.nan,float);folds=[]
    for f in sorted(set(fold.tolist())):
        te=fold==f;held=sorted(set(g[te].tolist()));tr=~np.isin(g0,held)
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.03,class_weight="balanced",max_iter=5000,random_state=0))
        m.fit(X0[tr],y0[tr]);pred[te]=m.predict_proba(X[te])[:,1]
        folds.append({"fold":int(f),"held":held,"train_rows":int(tr.sum()),"test_rows":int(te.sum())})
        print("FOLD",f,"test",int(te.sum()),flush=True)
    out={"schema":"asmr_nextgen_uncertain_stereo_m2d_oof_v1","metrics":metrics(y,pred,w),"folds":folds}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(args.out.with_suffix(".npz"),p=pred,indices=st["indices"],y=y,weight=w,fold=fold,p_base=st["p_base"])
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
