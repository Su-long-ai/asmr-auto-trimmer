from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--interval",type=Path,required=True)
    ap.add_argument("--windows",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args();t0=time.time()

    iz=np.load(args.interval,allow_pickle=False)
    IX=iz["X"].astype(np.float32);iy=iz["y"].astype(int);iw=iz["duration"].astype(float)
    ipca=PCA(n_components=64,svd_solver="randomized",random_state=0)
    IZ=ipca.fit_transform(IX)
    ilr=LogisticRegression(C=1.0,max_iter=5000,random_state=0)
    ilr.fit(IZ,iy,sample_weight=iw)

    wz=np.load(args.windows,allow_pickle=False)
    wy=wz["y"].astype(int);ww=wz["weight"].astype(float)
    pcas=[];parts=[]
    for k in ("X2","X6","X12"):
        A=np.asarray(wz[k],np.float32)
        pca=PCA(n_components=64,svd_solver="randomized",random_state=0)
        Z=pca.fit_transform(A)
        pcas.append(pca);parts.append(Z[:,:32])
    W=np.concatenate(parts,axis=1)
    sc=StandardScaler().fit(W);Ws=sc.transform(W)
    wlr=LogisticRegression(C=.1,max_iter=5000,random_state=0)
    wlr.fit(Ws,wy,sample_weight=ww)

    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(
      args.out,
      interval_mean=ipca.mean_.astype(np.float32),
      interval_components=ipca.components_.astype(np.float32),
      interval_coef=ilr.coef_.reshape(-1).astype(np.float32),
      interval_intercept=np.float32(ilr.intercept_[0]),
      local2_mean=pcas[0].mean_.astype(np.float32),
      local2_components=pcas[0].components_[:32].astype(np.float32),
      local6_mean=pcas[1].mean_.astype(np.float32),
      local6_components=pcas[1].components_[:32].astype(np.float32),
      local12_mean=pcas[2].mean_.astype(np.float32),
      local12_components=pcas[2].components_[:32].astype(np.float32),
      local_scaler_mean=sc.mean_.astype(np.float32),
      local_scaler_scale=sc.scale_.astype(np.float32),
      local_coef=wlr.coef_.reshape(-1).astype(np.float32),
      local_intercept=np.float32(wlr.intercept_[0]),
    )
    meta={
      "schema":"asmr_nextgen_runtime_heads_v1",
      "authority":"FINAL_FIT_AFTER_ARCHITECTURE_SELECTION_NOT_EVALUATION_EVIDENCE",
      "interval_training":{"rows":len(iy),"keep":int(iy.sum()),"delete":int((1-iy).sum()),"pca":64,"C":1.0},
      "window_training":{"rows":len(wy),"keep":int(wy.sum()),"delete":int((1-wy).sum()),"pca_each":64,"used_each":32,"C":.1},
      "selector":{
        "alpha_local":.15,"alpha_interval":.85,"beta_contrast60":.25,
        "bias":.25,"segment_cost":4.0,"min_keep_s":6.0
      },
      "training_sources":{"interval_sha256":sha(args.interval),"window_sha256":sha(args.windows)},
      "elapsed_s":time.time()-t0,
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(meta,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
