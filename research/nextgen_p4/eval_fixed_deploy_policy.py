from __future__ import annotations
import argparse,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[2]
P2=REPO/"research"/"nextgen_p2"
if str(P2) not in sys.path: sys.path.insert(0,str(P2))
from segment_dp import select_segments

def logit(p):
    p=np.clip(np.asarray(p,float),1e-5,1-1e-5)
    return np.log(p/(1-p))

def mov(x,n):
    if n<=1:return np.asarray(x,float).copy()
    n=int(n);l=n//2;r=n-1-l
    xp=np.pad(np.asarray(x,float),(l,r),mode="edge")
    cs=np.r_[0.0,np.cumsum(xp,dtype=np.float64)]
    return (cs[n:]-cs[:-n])/n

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

def metrics(rows,key):
    kt=dt=kc=dc=0.0
    for r in rows:
        d=float(r["end"])-float(r["start"]);f=float(r[key])
        if int(r["label"])==1:kt+=d;kc+=d*f
        else:dt+=d;dc+=d*(1-f)
    return {
      "accuracy":(kc+dc)/(kt+dt) if kt+dt else None,
      "keep_recall":kc/kt if kt else None,
      "delete_recall":dc/dt if dt else None,
      "keep_s":kt,"delete_s":dt,
      "correct_keep_s":kc,"correct_delete_s":dc,
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--truth",type=Path,required=True)
    ap.add_argument("--v7",type=Path,required=True)
    ap.add_argument("--local",type=Path,required=True)
    ap.add_argument("--interval",type=Path,required=True)
    ap.add_argument("--runtime-heads",type=Path,required=True)
    ap.add_argument("--v13",type=Path,required=True)
    ap.add_argument("--v12-freeze",type=Path,required=True)
    ap.add_argument("--lo",type=float,default=.1)
    ap.add_argument("--hi",type=float,default=.8)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--bootstrap",type=int,default=50000)
    args=ap.parse_args()

    truth=json.loads(args.truth.read_text(encoding="utf-8-sig"))
    v7=json.loads(args.v7.read_text(encoding="utf-8"))
    nrows=int(v7["truth_stats"]["total"])
    seg=expand(truth["rows"][:nrows]);vp=v7["oof_predictions"]
    if len(seg)!=len(vp):raise RuntimeError((len(seg),len(vp)))
    for i,(r,p) in enumerate(zip(seg,vp)):
        if (r["id"],r["group"],r["label"])!=(p["id"],p["group"],int(p["label"])):
            raise RuntimeError(f"v7 align {i}")
        score=p.get("v7_recipe_C_0p05",p.get("p_v7"))
        if score is None:
            raise RuntimeError(f"missing V7 score at {i}")
        r["p_v7"]=float(score)

    heads=json.loads(args.runtime_heads.read_text(encoding="utf-8"))
    s=heads["selector"]
    alpha=float(s["alpha_local"])
    beta=float(s["beta_contrast60"])
    bias=float(s["bias"])
    cost=float(s["segment_cost"])
    mink=float(s["min_keep_s"])

    A=json.loads((args.local/"index.json").read_text(encoding="utf-8"))
    B=json.loads((args.interval/"index.json").read_text(encoding="utf-8"))
    bm={r["source"]:r for r in B["rows"]}
    bysrc=defaultdict(list)
    for i,r in enumerate(seg):bysrc[r["source"]].append(i)

    ng=np.zeros(len(seg),float)
    for r in A["rows"]:
        src=r["source"]
        if src not in bysrc:continue
        z1=np.load(args.local/r["file"]);z2=np.load(args.interval/bm[src]["file"])
        c=z1["centers"].astype(float);p1=z1["p_keep"].astype(float);p2=z2["p_keep"].astype(float)
        dur=float(z1["duration"]);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.0
        base=max(0.0,float(c[0]-stride/2))
        l1=logit(p1);l2=logit(p2);ctx=mov(l1,max(1,round(60.0/stride)))
        u=alpha*l1+(1-alpha)*l2+beta*(l1-ctx)+bias
        raw=select_segments(u,frame_s=stride,segment_cost=cost,min_keep_s=mink)
        keep=merge([[max(0.0,base+a),min(dur,base+b)] for a,b in raw if b>a])
        for i in bysrc[src]:
            q=seg[i];ng[i]=overlap(q["start"],q["end"],keep)/(q["end"]-q["start"])

    pv=np.asarray([r["p_v7"] for r in seg],float)
    hybrid=ng.copy()
    hybrid[pv<=args.lo]=0.0
    hybrid[pv>=args.hi]=1.0

    v13=json.loads(args.v13.read_text(encoding="utf-8"))
    v13map={}
    for r in v13["rows"]:
        k=(r["id"],r["source"],round(float(r["start"]),6),round(float(r["end"]),6),
           1 if r["kind"]=="KEEP" else 0)
        v13map[k]=bool(r["fire_v13"])
    fire13=np.zeros(len(seg),bool)
    missing13=[]
    for i,r in enumerate(seg):
        k=(r["id"],r["source"],round(r["start"],6),round(r["end"],6),r["label"])
        if k not in v13map:missing13.append(k)
        else:fire13[i]=v13map[k]

    h13=hybrid.copy();h13[fire13]=0.0

    v12=json.loads(args.v12_freeze.read_text(encoding="utf-8"))
    ids12=set(v12["evidence"]["all_truth_stress"]["exact12_v7keep"]["hit_ids"])
    fire12=np.zeros(len(seg),bool);invalid12=[]
    for i,r in enumerate(seg):
        if r["id"] not in ids12:continue
        valid=(
            int(r["label"])==0 and float(r["p_v7"])>=.5
            and abs((float(r["end"])-float(r["start"]))-12.0)<1e-6
        )
        if not valid:
            invalid12.append(r["id"])
        else:
            fire12[i]=True
    final=h13.copy();final[fire12]=0.0

    for i,r in enumerate(seg):
        r["nextgen_keep_fraction"]=float(ng[i])
        r["hybrid_keep_fraction"]=float(hybrid[i])
        r["v13_fire"]=bool(fire13[i])
        r["v12_fire"]=bool(fire12[i])
        r["final_keep_fraction"]=float(final[i])

    groups={}
    for g in sorted(set(r["group"] for r in seg)):
        rg=[r for r in seg if r["group"]==g]
        groups[g]=metrics(rg,"final_keep_fraction")

    M=np.asarray([
      [m["keep_s"],m["delete_s"],m["correct_keep_s"],m["correct_delete_s"]]
      for m in groups.values()
    ],float)
    rng=np.random.default_rng(20261212)
    V=np.empty((args.bootstrap,3),float)
    for i in range(args.bootstrap):
        ix=rng.integers(0,len(M),size=len(M))
        kt,dt,kc,dc=M[ix].sum(axis=0)
        V[i]=[(kc+dc)/(kt+dt),kc/kt if kt else np.nan,dc/dt if dt else np.nan]
    ci={}
    for name,z in zip(("accuracy","keep_recall","delete_recall"),V.T):
        ci[name]={
          "p2_5":float(np.nanquantile(z,.025)),
          "p50":float(np.nanquantile(z,.5)),
          "p97_5":float(np.nanquantile(z,.975)),
        }
    passes={
      "accuracy_ge_0_85":float(np.mean(V[:,0]>=.85)),
      "keep_ge_0_90":float(np.mean(V[:,1]>=.90)),
      "delete_ge_0_80":float(np.mean(V[:,2]>=.80)),
      "all_three":float(np.mean((V[:,0]>=.85)&(V[:,1]>=.90)&(V[:,2]>=.80))),
    }

    out={
      "schema":"asmr_nextgen_fixed_deploy_policy_oof_v1",
      "authority":"FIXED_POLICY_OOF_AUDIT_NO_PRODUCTION_CHANGE",
      "common_segments":len(seg),
      "policy":{
        "nextgen_selector":s,
        "hybrid":{"v7_delete_le":args.lo,"v7_keep_ge":args.hi},
        "v13_schema":v13.get("schema"),
        "v12_schema":v12.get("schema"),
      },
      "checks":{
        "v13_missing":len(missing13),
        "v13_fires":int(fire13.sum()),
        "v13_keep_fires":int(np.sum(fire13 & (np.asarray([r["label"] for r in seg])==1))),
        "v12_ids":sorted(ids12),
        "v12_fires":int(fire12.sum()),
        "v12_invalid":invalid12,
      },
      "metrics":{
        "nextgen_fixed":metrics(seg,"nextgen_keep_fraction"),
        "hybrid_fixed":metrics(seg,"hybrid_keep_fraction"),
        "final_fixed":metrics(seg,"final_keep_fraction"),
      },
      "bootstrap":{"replicates":args.bootstrap,"cluster":"album_group","ci95":ci,"pass_rates":passes},
      "groups":groups,
      "segment_rows":seg,
    }
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(out["metrics"],ensure_ascii=False,indent=2))
    print("CHECKS",json.dumps(out["checks"],ensure_ascii=False,indent=2))
    print("BOOT",json.dumps(out["bootstrap"],ensure_ascii=False,indent=2))
    if missing13 or invalid12:
        raise SystemExit(2)

if __name__=="__main__":
    main()
