from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

def sha256(path:Path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--windows",type=Path,required=True)
    ap.add_argument("--oof",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--pca",type=int,default=64)
    args=ap.parse_args()
    z=np.load(args.windows)
    X=z["X"].astype(np.float32);y=z["y"].astype(np.int8);w=z["weight"].astype(float)
    n=min(args.pca,len(y)-1,X.shape[1])
    pca=PCA(n_components=n,svd_solver="randomized",random_state=0)
    Z=pca.fit_transform(X)
    model=LogisticRegression(C=.1,max_iter=5000,random_state=0)
    model.fit(Z,y,sample_weight=w)
    # Majority/median of outer-fold choices from the promoted OOF candidate.
    oof=json.loads(args.oof.read_text(encoding="utf-8"))
    folds=oof["folds"]
    alphas=[float(x["alpha_relative"]) for x in folds]
    costs=[float(x["selected_config"]["transition_cost"]) for x in folds]
    biases=[float(x["selected_config"]["keep_bias"]) for x in folds]
    bridges=[float(x["selected_config"]["bridge_drop_s"]) for x in folds]
    fixed={
        "alpha_relative":float(np.median(alphas)),
        "transition_cost":float(np.median(costs)),
        "keep_bias":float(np.median(biases)),
        "min_keep_s":4.0,"min_drop_s":1.0,
        "bridge_drop_s":float(np.median(bridges)),
    }
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(
        args.out,
        pca_mean=pca.mean_.astype(np.float32),
        pca_components=pca.components_.astype(np.float32),
        logistic_coef=model.coef_.reshape(-1).astype(np.float32),
        logistic_intercept=np.asarray(model.intercept_,np.float32),
    )
    meta={
        "schema":"asmr_nextgen_track_relative_model_v1",
        "training_rows":int(len(y)),"feature_dim":int(X.shape[1]),
        "pca_dim":int(n),"logistic_C":.1,
        "training_dataset_sha256":sha256(args.windows),
        "outer_oof_reference":str(args.oof.resolve()),
        "outer_oof_metrics":oof["overall"],
        "fixed_runtime_config_provisional":fixed,
        "note":"runtime config is median of outer-fold train-selected values; validate fixed-config OOF before promotion",
    }
    args.out.with_suffix(".json").write_text(
        json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(meta,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
