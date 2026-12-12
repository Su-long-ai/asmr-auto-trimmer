from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[2]
P2=REPO/"research"/"nextgen_p2"
if str(P2) not in sys.path:sys.path.insert(0,str(P2))
from segment_dp import select_segments

ALPHA_LOCAL=.15
BETA_CONTRAST=.25
BIAS=.25
SEGMENT_COST=4.0
MIN_KEEP_S=6.0

def logit(p):
    p=np.clip(np.asarray(p,float),1e-5,1-1e-5)
    return np.log(p/(1-p))

def moving_mean(x,n):
    if n<=1:return x.copy()
    l=n//2;r=n-1-l
    xp=np.pad(x,(l,r),mode="edge")
    cs=np.r_[0.0,np.cumsum(xp,dtype=np.float64)]
    return (cs[n:]-cs[:-n])/n

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--local",type=Path,required=True)
    ap.add_argument("--interval",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    A=json.loads((args.local/"index.json").read_text(encoding="utf-8"))
    B=json.loads((args.interval/"index.json").read_text(encoding="utf-8"))
    bm={r["source"]:r for r in B["rows"]}
    sources={};rows=[];t0=time.time()
    for n,r in enumerate(A["rows"],1):
        src=r["source"];z1=np.load(args.local/r["file"]);z2=np.load(args.interval/bm[src]["file"])
        c=z1["centers"].astype(float);p1=z1["p_keep"].astype(float);p2=z2["p_keep"].astype(float)
        duration=float(z1["duration"])
        if len(p1)!=len(p2) or not np.allclose(c,z2["centers"],atol=1e-6):raise RuntimeError("timeline mismatch "+src)
        stride=float(np.median(np.diff(c))) if len(c)>1 else 1.0
        base=max(0.0,float(c[0]-stride/2))
        l1=logit(p1);l2=logit(p2)
        ctx=moving_mean(l1,max(1,round(60.0/stride)))
        utility=ALPHA_LOCAL*l1+(1-ALPHA_LOCAL)*l2+BETA_CONTRAST*(l1-ctx)+BIAS
        seg=select_segments(utility,frame_s=stride,segment_cost=SEGMENT_COST,min_keep_s=MIN_KEEP_S)
        keep=[[max(0.0,base+a),min(duration,base+b)] for a,b in seg if b>a]
        # clip and remove zero-length artifacts
        keep=[[float(a),float(b)] for a,b in keep if b-a>1e-6]
        sources[src]={"keep":keep,"duration_s":duration}
        rows.append({"source":src,"segments":len(keep),"keep_s":sum(b-a for a,b in keep),"duration_s":duration})
    out={"schema":"asmr_nextgen_frozen_candidate_v1",
         "parameters":{"alpha_local":ALPHA_LOCAL,"alpha_interval":1-ALPHA_LOCAL,
                       "beta_contrast60":BETA_CONTRAST,"bias":BIAS,
                       "segment_cost":SEGMENT_COST,"min_keep_s":MIN_KEEP_S},
         "sources":sources,
         "summary":{"source_count":len(rows),"segment_count":sum(x["segments"] for x in rows),
                    "keep_hours":sum(x["keep_s"] for x in rows)/3600,
                    "source_hours":sum(x["duration_s"] for x in rows)/3600,
                    "elapsed_s":time.time()-t0}}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(out["summary"],indent=2))
if __name__=="__main__":main()
