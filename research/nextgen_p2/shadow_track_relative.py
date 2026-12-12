from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[2]
P2=REPO/"research"/"nextgen_p2"
if str(P2) not in sys.path:sys.path.insert(0,str(P2))
from selector import SelectorConfig,select_keep

LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path:sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core


def load_asset(path:Path):
    z=np.load(path)
    meta=json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return z,meta


def score(X,z):
    X=np.asarray(X,np.float32)
    Z=(X-z["pca_mean"])@z["pca_components"].T
    l=Z@z["logistic_coef"]+float(z["logistic_intercept"].reshape(-1)[0])
    return np.asarray(l,float)


def run(source:Path,asset:Path):
    t0=time.perf_counter()
    X,c,d,timing=core.extract_decision_features(source.resolve())
    t_feat=time.perf_counter()
    z,meta=load_asset(asset)
    l=score(X,z)
    med=float(np.median(l));q25,q75=np.quantile(l,[.25,.75])
    rel=(l-med)/max(float(q75-q25),.5)
    cfgm=meta["fixed_runtime_config_provisional"]
    utility=l+float(cfgm["alpha_relative"])*rel
    p=1/(1+np.exp(-np.clip(utility,-40,40)))
    cfg=SelectorConfig(
        transition_cost=float(cfgm["transition_cost"]),
        keep_bias=float(cfgm["keep_bias"]),
        min_keep_s=float(cfgm["min_keep_s"]),
        min_drop_s=float(cfgm["min_drop_s"]),
        bridge_drop_s=float(cfgm["bridge_drop_s"]),
    )
    keep,mask,u=select_keep(p,c,d,cfg)
    t_end=time.perf_counter()
    return {
        "schema":"asmr_nextgen_shadow_track_relative_v1",
        "source":str(source.resolve()),"duration_s":float(d),
        "keep":keep,
        "keep_s":float(sum(b-a for a,b in keep)),
        "keep_ratio":float(sum(b-a for a,b in keep)/max(d,1e-9)),
        "keep_segments":len(keep),
        "model":meta,
        "timing":{
            "feature_s":t_feat-t0,
            "score_select_s":t_end-t_feat,
            "total_s":t_end-t0,
            "feature_detail":timing,
        },
    }


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("source",type=Path)
    ap.add_argument("--asset",type=Path,required=True)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    r=run(args.source,args.asset)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(r,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
