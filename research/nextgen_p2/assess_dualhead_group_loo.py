from __future__ import annotations
import argparse,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[2]
for q in (REPO/"research"/"nextgen_p0", REPO/"research"/"nextgen_p2"):
    if str(q) not in sys.path: sys.path.insert(0,str(q))
from benchmark import load_raw_intervals,canonicalize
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

def overlap(a,b,spans):
    return min(sum(max(0.0,min(b,z)-max(a,x)) for x,z in spans),max(0.0,b-a))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--local",type=Path,required=True)
    ap.add_argument("--interval",type=Path,required=True)
    ap.add_argument("--labels",type=Path,required=True)
    ap.add_argument("--loo",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--bootstrap",type=int,default=50000)
    args=ap.parse_args()

    A=json.loads((args.local/"index.json").read_text(encoding="utf-8"))
    B=json.loads((args.interval/"index.json").read_text(encoding="utf-8"))
    bm={r["source"]:r for r in B["rows"]}
    loo=json.loads(args.loo.read_text(encoding="utf-8"))
    choices={x["group"]:tuple(float(v) for v in x["params"]) for x in loo["choices"]}

    _,raw=load_raw_intervals(args.labels)
    truth=[x for x in canonicalize(raw) if x.primary_eligible]
    bysrc=defaultdict(list)
    for x in truth:bysrc[x.source].append(x)

    stats={g:{"kt":0.0,"dt":0.0,"kc":0.0,"dc":0.0,"segments":0,"sources":0} for g in choices}
    for r in A["rows"]:
        src=r["source"]
        if src not in bysrc: continue
        g=bysrc[src][0].group
        par=choices[g]
        alpha,beta,bias,cost,mink=par
        z1=np.load(args.local/r["file"])
        z2=np.load(args.interval/bm[src]["file"])
        c=z1["centers"].astype(float)
        p1=z1["p_keep"].astype(float)
        p2=z2["p_keep"].astype(float)
        dur=float(z1["duration"])
        stride=float(np.median(np.diff(c))) if len(c)>1 else 1.0
        base=max(0.0,float(c[0]-stride/2))
        l1=logit(p1);l2=logit(p2)
        ctx=mov(l1,max(1,round(60.0/stride)))
        u=alpha*l1+(1-alpha)*l2+beta*(l1-ctx)+bias
        seg=select_segments(u,frame_s=stride,segment_cost=cost,min_keep_s=mink)
        spans=[[max(0.0,base+a),min(dur,base+b)] for a,b in seg if b>a]
        q=stats[g];q["segments"]+=len(spans);q["sources"]+=1
        for iv in bysrc[src]:
            kept=overlap(iv.start,iv.end,spans)
            if iv.label=="KEEP":
                q["kt"]+=iv.duration;q["kc"]+=kept
            else:
                q["dt"]+=iv.duration;q["dc"]+=iv.duration-kept

    def summarize(q):
        kt=q["kt"];dt=q["dt"];kc=q["kc"];dc=q["dc"];den=kt+dt
        return {
          "accuracy":(kc+dc)/den if den else None,
          "keep_recall":kc/kt if kt else None,
          "delete_recall":dc/dt if dt else None,
          "keep_s":kt,"delete_s":dt,
          "correct_keep_s":kc,"correct_delete_s":dc,
          "segments":int(q.get("segments",0)),"sources":int(q.get("sources",0)),
        }

    group_rows=[]
    total={"kt":0.0,"dt":0.0,"kc":0.0,"dc":0.0,"segments":0,"sources":0}
    for g,q in stats.items():
        row={"group":g,"params":choices[g],**summarize(q)}
        group_rows.append(row)
        for k in total: total[k]+=q[k]
    group_rows.sort(key=lambda r:r["accuracy"])
    overall=summarize(total)

    # Cluster bootstrap by album/group. Each resample draws the same number of
    # groups with replacement and aggregates supervised seconds.
    names=list(stats)
    mat=np.asarray([[stats[g][k] for k in ("kt","dt","kc","dc")] for g in names],float)
    rng=np.random.default_rng(20261212)
    vals=np.empty((args.bootstrap,3),float)
    for i in range(args.bootstrap):
        ix=rng.integers(0,len(names),size=len(names))
        kt,dt,kc,dc=mat[ix].sum(axis=0)
        vals[i,0]=(kc+dc)/(kt+dt)
        vals[i,1]=kc/kt if kt else np.nan
        vals[i,2]=dc/dt if dt else np.nan
    cis={}
    for j,name in enumerate(("accuracy","keep_recall","delete_recall")):
        a=vals[:,j]
        cis[name]={
          "p2_5":float(np.nanquantile(a,.025)),
          "p50":float(np.nanquantile(a,.50)),
          "p97_5":float(np.nanquantile(a,.975)),
        }
    pass_rates={
      "accuracy_ge_0_85":float(np.mean(vals[:,0]>=.85)),
      "keep_ge_0_90":float(np.mean(vals[:,1]>=.90)),
      "delete_ge_0_80":float(np.mean(vals[:,2]>=.80)),
      "all_three":float(np.mean((vals[:,0]>=.85)&(vals[:,1]>=.90)&(vals[:,2]>=.80))),
    }
    out={
      "schema":"asmr_nextgen_p2_dualhead_group_loo_stability_v1",
      "overall":overall,
      "bootstrap":{"replicates":args.bootstrap,"cluster":"album_group","ci95":cis,"pass_rates":pass_rates},
      "groups":group_rows,
    }
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print("OVERALL",json.dumps(overall,ensure_ascii=False))
    print("CI95",json.dumps(cis,ensure_ascii=False))
    print("PASS",json.dumps(pass_rates,ensure_ascii=False))
    print("WORST")
    for r in group_rows[:8]:
        print(json.dumps({k:r[k] for k in ("group","accuracy","keep_recall","delete_recall","keep_s","delete_s","params")},ensure_ascii=False))
if __name__=="__main__": main()
