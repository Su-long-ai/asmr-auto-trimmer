from __future__ import annotations
import argparse,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[2]
P2=REPO/"research"/"nextgen_p2"
if str(P2) not in sys.path:sys.path.insert(0,str(P2))
from segment_dp import select_segments

LO=(0.001,0.003,0.01,0.03,0.05,0.1,0.2,0.3,0.4)
HI=(0.6,0.7,0.8,0.9,0.95,0.97,0.99,0.997,0.999)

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
def metrics(rows,frac):
    kt=dt=kc=dc=0.0
    for r,f in zip(rows,frac):
        d=float(r["end"])-float(r["start"])
        if int(r["label"])==1:kt+=d;kc+=d*f
        else:dt+=d;dc+=d*(1-f)
    return {"accuracy":(kc+dc)/(kt+dt) if kt+dt else None,
            "keep_recall":kc/kt if kt else None,
            "delete_recall":dc/dt if dt else None,
            "keep_s":kt,"delete_s":dt,"correct_keep_s":kc,"correct_delete_s":dc}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--v7-current",type=Path,required=True)
    ap.add_argument("--local",type=Path,required=True)
    ap.add_argument("--interval",type=Path,required=True)
    ap.add_argument("--nextgen-loo",type=Path,required=True)
    ap.add_argument("--v12-freeze",type=Path,required=True)
    ap.add_argument("--v13",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--keep-target",type=float,default=.92)
    ap.add_argument("--delete-target",type=float,default=.80)
    ap.add_argument("--bootstrap",type=int,default=50000)
    args=ap.parse_args()

    v7=json.loads(args.v7_current.read_text(encoding="utf-8"))
    seg=[dict(r) for r in v7["rows"]]
    groups=np.asarray([r["group"] for r in seg])
    bysrc=defaultdict(list)
    for i,r in enumerate(seg):bysrc[r["source"]].append(i)

    A=json.loads((args.local/"index.json").read_text(encoding="utf-8"))
    B=json.loads((args.interval/"index.json").read_text(encoding="utf-8"))
    bm={r["source"]:r for r in B["rows"]}
    ng=json.loads(args.nextgen_loo.read_text(encoding="utf-8"))
    ngpar={x["group"]:tuple(float(v) for v in x["params"]) for x in ng["choices"]}

    ng_frac=np.zeros(len(seg),float)
    for r in A["rows"]:
        src=r["source"]
        if src not in bysrc:continue
        g=seg[bysrc[src][0]]["group"]
        alpha,beta,bias,cost,mink=ngpar[g]
        z1=np.load(args.local/r["file"]);z2=np.load(args.interval/bm[src]["file"])
        c=z1["centers"].astype(float);p1=z1["p_keep"].astype(float);p2=z2["p_keep"].astype(float);dur=float(z1["duration"])
        stride=float(np.median(np.diff(c))) if len(c)>1 else 1.0;base=max(0.0,float(c[0]-stride/2))
        l1=logit(p1);l2=logit(p2);ctx=mov(l1,max(1,round(60.0/stride)))
        u=alpha*l1+(1-alpha)*l2+beta*(l1-ctx)+bias
        raw=select_segments(u,frame_s=stride,segment_cost=cost,min_keep_s=mink)
        keep=merge([[max(0.0,base+a),min(dur,base+b)] for a,b in raw if b>a])
        for i in bysrc[src]:
            q=seg[i];ng_frac[i]=overlap(q["start"],q["end"],keep)/(q["end"]-q["start"])

    pv=np.asarray([float(r["p_v7"]) for r in seg])
    v7_frac=(pv>=.5).astype(float)
    params=[(lo,hi) for lo in LO for hi in HI if lo<hi]
    def hybrid(lo,hi):
        q=ng_frac.copy();q[pv<=lo]=0.0;q[pv>=hi]=1.0;return q

    # Strict group-LOO threshold selection.
    pred=np.zeros(len(seg),float);choices=[]
    for hold in sorted(set(groups.tolist())):
        tr=groups!=hold;te=~tr;train_rows=[r for r,x in zip(seg,tr) if x]
        opts=[]
        for lo,hi in params:
            f=hybrid(lo,hi);m=metrics(train_rows,f[tr])
            strict=(m["keep_recall"] is not None and m["delete_recall"] is not None
                    and m["keep_recall"]>=args.keep_target and m["delete_recall"]>=args.delete_target)
            opts.append((strict,m["accuracy"],m["keep_recall"] or -1,m["delete_recall"] or -1,lo,hi,m,f))
        stricts=[x for x in opts if x[0]]
        pool=stricts or [x for x in opts if x[2]>=args.keep_target] or opts
        best=max(pool,key=lambda x:(x[1],x[3],x[2]))
        _,_,_,_,lo,hi,tm,f=best;pred[te]=f[te]
        held=[r for r,x in zip(seg,te) if x]
        choices.append({"group":hold,"lo":lo,"hi":hi,"train":tm,"heldout":metrics(held,pred[te]),"train_strict":bool(stricts)})

    # Fixed external V13 guard, exact interval mapping.
    v13=json.loads(args.v13.read_text(encoding="utf-8"));v13map={}
    for r in v13["rows"]:
        k=(r["id"],r["source"],round(float(r["start"]),6),round(float(r["end"]),6),1 if r["kind"]=="KEEP" else 0)
        v13map[k]=bool(r["fire_v13"])
    fire13=np.zeros(len(seg),bool);missing13=0
    for i,r in enumerate(seg):
        k=(r["id"],r["source"],round(float(r["start"]),6),round(float(r["end"]),6),int(r["label"]))
        if k in v13map:fire13[i]=v13map[k]
        else:missing13+=1

    # Fixed V12 all-truth stress hits. Exact12 only, and only DELETE labels.
    v12=json.loads(args.v12_freeze.read_text(encoding="utf-8"))
    ids12=set(v12["evidence"]["all_truth_stress"]["all"]["hit_ids"])
    fire12=np.asarray([
        r["id"] in ids12 and int(r["label"])==0 and abs((float(r["end"])-float(r["start"]))-12.0)<1e-3
        for r in seg],bool)

    p13=pred.copy();p13[fire13]=0.0
    p1213=p13.copy();p1213[fire12]=0.0

    group_stats={}
    for g in sorted(set(groups.tolist())):
        ix=groups==g;rr=[r for r,x in zip(seg,ix) if x]
        group_stats[g]=metrics(rr,p1213[ix])

    overall={
      "v7":metrics(seg,v7_frac),
      "nextgen":metrics(seg,ng_frac),
      "hybrid":metrics(seg,pred),
      "hybrid_plus_v13":metrics(seg,p13),
      "hybrid_plus_v12_v13":metrics(seg,p1213),
    }

    # Album-cluster bootstrap on final combo.
    grow=list(group_stats.values())
    M=np.asarray([[x["keep_s"],x["delete_s"],x["correct_keep_s"],x["correct_delete_s"]] for x in grow],float)
    rng=np.random.default_rng(20261212);V=np.empty((args.bootstrap,3),float)
    for i in range(args.bootstrap):
        ix=rng.integers(0,len(M),size=len(M));kt,dt,kc,dc=M[ix].sum(0)
        V[i]=[(kc+dc)/(kt+dt),kc/kt if kt else np.nan,dc/dt if dt else np.nan]
    ci={k:{"p2_5":float(np.nanquantile(z,.025)),"p50":float(np.nanquantile(z,.5)),"p97_5":float(np.nanquantile(z,.975))}
        for k,z in zip(("accuracy","keep_recall","delete_recall"),V.T)}
    passes={"accuracy_ge_0_85":float(np.mean(V[:,0]>=.85)),
            "keep_ge_0_90":float(np.mean(V[:,1]>=.90)),
            "delete_ge_0_80":float(np.mean(V[:,2]>=.80)),
            "all_three":float(np.mean((V[:,0]>=.85)&(V[:,1]>=.90)&(V[:,2]>=.80)))}

    out={"schema":"asmr_nextgen_current_full_hybrid_residuals_v1",
         "authority":{"v7":"STRICT_GROUP_LOO_CURRENT_353","nextgen":"STRICT_GROUP_LOO_SELECTOR","v12_v13":"FIXED_EXTERNAL_GUARDS"},
         "truth_rows":v7["truth_rows"],"segments":len(seg),"groups":len(set(groups.tolist())),
         "metrics":overall,"hybrid_choices":choices,
         "guards":{"v13_fires":int(fire13.sum()),"v13_keep_fires":int(np.sum(fire13 & (np.asarray([r["label"] for r in seg])==1))),
                   "v13_missing":missing13,"v12_fires":int(fire12.sum()),"v12_keep_fires":int(np.sum(fire12 & (np.asarray([r["label"] for r in seg])==1))),
                   "v12_unique_over_v13":int(np.sum(fire12 & ~fire13))},
         "bootstrap":{"replicates":args.bootstrap,"cluster":"album_group","ci95":ci,"pass_rates":passes},
         "groups_final":group_stats,
         "rows":[{**r,"nextgen_keep_fraction":float(n),"hybrid_keep_fraction":float(h),
                  "v13_fire":bool(a),"v12_fire":bool(b),"final_keep_fraction":float(f)}
                 for r,n,h,a,b,f in zip(seg,ng_frac,pred,fire13,fire12,p1213)]}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print("METRICS",json.dumps(overall,ensure_ascii=False,indent=2))
    print("GUARDS",json.dumps(out["guards"],ensure_ascii=False))
    print("BOOTSTRAP",json.dumps(out["bootstrap"],ensure_ascii=False,indent=2))
if __name__=="__main__":main()
