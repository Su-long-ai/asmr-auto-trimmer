from __future__ import annotations
import argparse,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[2]
P2=REPO/"research"/"nextgen_p2"
if str(P2) not in sys.path:sys.path.insert(0,str(P2))
from segment_dp import select_segments

def logit(p):
    p=np.clip(np.asarray(p,float),1e-5,1-1e-5);return np.log(p/(1-p))
def mov(x,n):
    if n<=1:return np.asarray(x,float).copy()
    n=int(n);l=n//2;r=n-1-l;xp=np.pad(np.asarray(x,float),(l,r),mode="edge")
    cs=np.r_[0.0,np.cumsum(xp,dtype=np.float64)];return (cs[n:]-cs[:-n])/n
def merge(spans):
    xs=sorted([[float(a),float(b)] for a,b in spans if b>a]);out=[]
    for a,b in xs:
        if not out or a>out[-1][1]+1e-8:out.append([a,b])
        else:out[-1][1]=max(out[-1][1],b)
    return out
def overlap(a,b,spans):
    return min(sum(max(0.0,min(b,z)-max(a,x)) for x,z in spans),max(0.0,b-a))

def expand(rows):
    seg=[]
    for r in rows:
        base={"id":r["id"],"group":r.get("group",""),"source":r["source"],"round":r.get("round","")}
        if r["kind"] in ("KEEP","DELETE"):
            a,b=float(r["start_s"]),float(r["end_s"])
            if b>a:seg.append({**base,"label":1 if r["kind"]=="KEEP" else 0,"start":a,"end":b})
        elif r["kind"]=="PARTIAL_KEEP":
            for a,b in r.get("resolved_original_keep",[]):
                a,b=float(a),float(b)
                if b>a:seg.append({**base,"label":1,"start":a,"end":b})
            for a,b in r.get("resolved_original_delete",[]):
                a,b=float(a),float(b)
                if b-a>=.2:seg.append({**base,"label":0,"start":a,"end":b})
    return seg

def metrics(seg,frac):
    kt=dt=kc=dc=0.0
    for r,f in zip(seg,frac):
        d=r["end"]-r["start"]
        if r["label"]==1:kt+=d;kc+=d*f
        else:dt+=d;dc+=d*(1-f)
    return {"accuracy":(kc+dc)/(kt+dt) if kt+dt else None,
            "keep_recall":kc/kt if kt else None,
            "delete_recall":dc/dt if dt else None,
            "keep_s":kt,"delete_s":dt,"correct_keep_s":kc,"correct_delete_s":dc}

def key(r):
    return (r["id"],r["source"],round(float(r["start"]),6),round(float(r["end"]),6),
            1 if str(r.get("kind","")).upper()=="KEEP" else 0)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--truth",type=Path,required=True)
    ap.add_argument("--v7",type=Path,required=True)
    ap.add_argument("--local",type=Path,required=True)
    ap.add_argument("--interval",type=Path,required=True)
    ap.add_argument("--nextgen-loo",type=Path,required=True)
    ap.add_argument("--hybrid",type=Path,required=True)
    ap.add_argument("--v13",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()

    truth=json.loads(args.truth.read_text(encoding="utf-8-sig"))
    v7=json.loads(args.v7.read_text(encoding="utf-8"))
    nrows=int(v7["truth_stats"]["total"])
    seg=expand(truth["rows"][:nrows]);vp=v7["oof_predictions"]
    if len(seg)!=len(vp):raise RuntimeError((len(seg),len(vp)))
    for i,(r,p) in enumerate(zip(seg,vp)):
        if (r["id"],r["group"],r["label"])!=(p["id"],p["group"],int(p["label"])):
            raise RuntimeError(f"v7 align {i}")
        r["p_v7"]=float(p["v7_recipe_C_0p05"])

    A=json.loads((args.local/"index.json").read_text(encoding="utf-8"))
    B=json.loads((args.interval/"index.json").read_text(encoding="utf-8"))
    bm={r["source"]:r for r in B["rows"]}
    ng=json.loads(args.nextgen_loo.read_text(encoding="utf-8"))
    ngpar={x["group"]:tuple(float(v) for v in x["params"]) for x in ng["choices"]}
    hy=json.loads(args.hybrid.read_text(encoding="utf-8"))
    hypar={x["group"]:(float(x["lo"]),float(x["hi"])) for x in hy["nested_choices"]}
    bysrc=defaultdict(list)
    for i,r in enumerate(seg):bysrc[r["source"]].append(i)
    ng_frac=np.zeros(len(seg),float)
    for r in A["rows"]:
        src=r["source"]
        if src not in bysrc:continue
        g=seg[bysrc[src][0]]["group"];alpha,beta,bias,cost,mink=ngpar[g]
        z1=np.load(args.local/r["file"]);z2=np.load(args.interval/bm[src]["file"])
        c=z1["centers"].astype(float);p1=z1["p_keep"].astype(float);p2=z2["p_keep"].astype(float);dur=float(z1["duration"])
        stride=float(np.median(np.diff(c))) if len(c)>1 else 1.0;base=max(0.0,float(c[0]-stride/2))
        l1=logit(p1);l2=logit(p2);ctx=mov(l1,max(1,round(60.0/stride)))
        u=alpha*l1+(1-alpha)*l2+beta*(l1-ctx)+bias
        raw=select_segments(u,frame_s=stride,segment_cost=cost,min_keep_s=mink)
        keep=merge([[max(0.0,base+a),min(dur,base+b)] for a,b in raw if b>a])
        for i in bysrc[src]:
            q=seg[i];ng_frac[i]=overlap(q["start"],q["end"],keep)/(q["end"]-q["start"])

    hy_frac=ng_frac.copy()
    for i,r in enumerate(seg):
        lo,hi=hypar[r["group"]]
        if r["p_v7"]<=lo:hy_frac[i]=0.0
        elif r["p_v7"]>=hi:hy_frac[i]=1.0
    v7_frac=np.asarray([float(r["p_v7"]>=.5) for r in seg])

    v13=json.loads(args.v13.read_text(encoding="utf-8"))
    v13map={}
    for r in v13["rows"]:
        # Rows already use explicit KEEP/DELETE after partial expansion.
        k=(r["id"],r["source"],round(float(r["start"]),6),round(float(r["end"]),6),
           1 if r["kind"]=="KEEP" else 0)
        v13map[k]=bool(r["fire_v13"])
    fire=np.zeros(len(seg),bool);missing=[]
    for i,r in enumerate(seg):
        k=(r["id"],r["source"],round(r["start"],6),round(r["end"],6),r["label"])
        if k not in v13map:missing.append(k)
        else:fire[i]=v13map[k]
    def guarded(frac):
        q=np.asarray(frac,float).copy();q[fire]=0.0;return q

    labels=np.asarray([r["label"] for r in seg],int)
    hy13=guarded(hy_frac)
    group_metrics={}
    for g in sorted(set(r["group"] for r in seg)):
        ix=np.asarray([r["group"]==g for r in seg],bool)
        rows_g=[r for r,x in zip(seg,ix) if x]
        group_metrics[g]=metrics(rows_g,hy13[ix])
    out={
      "schema":"asmr_nextgen_hybrid_v13_residual_v1",
      "segments":len(seg),"v13_mapped":int(len(seg)-len(missing)),"v13_missing":len(missing),
      "v13_fires":int(fire.sum()),"v13_keep_fires":int(np.sum(fire & (np.asarray([r["label"] for r in seg])==1))),
      "metrics":{
        "v7":metrics(seg,v7_frac),
        "nextgen":metrics(seg,ng_frac),
        "hybrid":metrics(seg,hy_frac),
        "v7_plus_v13":metrics(seg,guarded(v7_frac)),
        "nextgen_plus_v13":metrics(seg,guarded(ng_frac)),
        "hybrid_plus_v13":metrics(seg,guarded(hy_frac)),
      },
      "groups":group_metrics,
      "segment_rows":[
        {
          **r,
          "p_v7":float(r["p_v7"]),
          "nextgen_keep_fraction":float(nf),
          "hybrid_keep_fraction":float(hf),
          "v13_fire":bool(vf),
          "hybrid_v13_keep_fraction":float(gf),
        }
        for r,nf,hf,vf,gf in zip(seg,ng_frac,hy_frac,fire,hy13)
      ],
      "fire_rows":[{**r,"fire_v13":bool(f)} for r,f in zip(seg,fire) if f],
      "missing_sample":[str(x) for x in missing[:20]],
    }
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(out["metrics"],ensure_ascii=False,indent=2))
    print("MAP",out["v13_mapped"],"/",len(seg),"fires",out["v13_fires"],"keep_fires",out["v13_keep_fires"])
if __name__=="__main__":main()
