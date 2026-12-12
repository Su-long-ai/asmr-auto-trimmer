from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO=Path(__file__).resolve().parents[2]
RUNTIME=REPO/"runtime"
LEGACY=Path(r"D:\cpod\speech_vad_eval")
for p in (RUNTIME,LEGACY):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
import asmr_v2_shadow as core
from nextgen_selector import NextgenSelector,_rolling_unit


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(np.asarray(x,float),-60,60)))


def fit_reference(interval,windows):
    iz=np.load(interval,allow_pickle=False)
    IX=iz["X"].astype(np.float32);iy=iz["y"].astype(int);iw=iz["duration"].astype(float)
    ipca=PCA(n_components=64,svd_solver="randomized",random_state=0)
    IZ=ipca.fit_transform(IX)
    ilr=LogisticRegression(C=1.0,max_iter=5000,random_state=0)
    ilr.fit(IZ,iy,sample_weight=iw)

    wz=np.load(windows,allow_pickle=False)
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
    return ipca,ilr,pcas,sc,wlr


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--interval",type=Path,required=True)
    ap.add_argument("--windows",type=Path,required=True)
    ap.add_argument("--candidate",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--sources",type=int,default=3)
    args=ap.parse_args();t0=time.time()

    ipca,ilr,pcas,sc,wlr=fit_reference(args.interval,args.windows)
    frozen=NextgenSelector()
    cand=json.loads(args.candidate.read_text(encoding="utf-8"))
    sources=list(cand["sources"])[:args.sources]
    rows=[]
    for src in sources:
        F,c,d,info=core.extract_decision_features(Path(src))
        F=np.asarray(F,np.float32);c=np.asarray(c,float)
        ref_interval=ilr.predict_proba(ipca.transform(F))[:,1]
        F6=_rolling_unit(F,c,6.0);F12=_rolling_unit(F,c,12.0)
        W=np.concatenate([
          pcas[0].transform(F)[:,:32],
          pcas[1].transform(F6)[:,:32],
          pcas[2].transform(F12)[:,:32],
        ],axis=1)
        ref_local=wlr.predict_proba(sc.transform(W))[:,1]
        got=frozen.score_features(F,c)
        plan=frozen.plan_features(F,c,d)
        rows.append({
          "source":src,"windows":len(F),"cache_hit":bool(info.get("cache_hit")),
          "interval_max_abs":float(np.max(np.abs(ref_interval-got["p_interval"]))),
          "interval_mean_abs":float(np.mean(np.abs(ref_interval-got["p_interval"]))),
          "local_max_abs":float(np.max(np.abs(ref_local-got["p_local"]))),
          "local_mean_abs":float(np.mean(np.abs(ref_local-got["p_local"]))),
          "segments":len(plan["keep"]),"keep_s":plan["keep_s"],
        })
        print(json.dumps(rows[-1],ensure_ascii=False),flush=True)

    max_interval=max(r["interval_max_abs"] for r in rows)
    max_local=max(r["local_max_abs"] for r in rows)
    passed=max_interval<=2e-5 and max_local<=2e-5
    out={"schema":"asmr_nextgen_p4_runtime_head_parity_v1","passed":passed,
         "max_interval_abs":max_interval,"max_local_abs":max_local,
         "sources":rows,"elapsed_s":time.time()-t0}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print("SUMMARY",json.dumps(out,ensure_ascii=False,indent=2),flush=True)
    raise SystemExit(0 if passed else 2)

if __name__=="__main__":main()
