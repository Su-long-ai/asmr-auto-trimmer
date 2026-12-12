from __future__ import annotations
import argparse,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[2]
P0=REPO/"research"/"nextgen_p0"
P2=REPO/"research"/"nextgen_p2"
for q in (P0,P2):
    if str(q) not in sys.path:sys.path.insert(0,str(q))
from segment_dp import select_segments

LO=(0.001,0.003,0.01,0.03,0.05,0.1,0.2,0.3,0.4)
HI=(0.6,0.7,0.8,0.9,0.95,0.97,0.99,0.997,0.999)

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
    xs=sorted([[float(a),float(b)] for a,b in spans if b>a])
    out=[]
    for a,b in xs:
        if not out or a>out[-1][1]+1e-8:out.append([a,b])
        else:out[-1][1]=max(out[-1][1],b)
    return out

def overlap(a,b,spans):
    return min(sum(max(0.0,min(b,z)-max(a,x)) for x,z in spans),max(0.0,b-a))

def expand_truth(rows):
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

def stats(rows,frac):
    kt=dt=kc=dc=0.0
    for r,f in zip(rows,frac):
        d=r["end"]-r["start"]
        if r["label"]==1:
            kt+=d;kc+=d*f
        else:
            dt+=d;dc+=d*(1-f)
    return {"accuracy":(kc+dc)/(kt+dt) if kt+dt else None,
            "keep_recall":kc/kt if kt else None,
            "delete_recall":dc/dt if dt else None,
            "keep_s":kt,"delete_s":dt,"correct_keep_s":kc,"correct_delete_s":dc}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--truth",type=Path,required=True)
    ap.add_argument("--v7",type=Path,required=True)
    ap.add_argument("--local",type=Path,required=True)
    ap.add_argument("--interval",type=Path,required=True)
    ap.add_argument("--loo",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--keep-target",type=float,default=.90)
    ap.add_argument("--delete-target",type=float,default=.80)
    args=ap.parse_args()

    truth=json.loads(args.truth.read_text(encoding="utf-8-sig"))
    v7=json.loads(args.v7.read_text(encoding="utf-8"))
    snapshot_rows=int((v7.get("truth_stats") or {}).get("total",len(truth["rows"])))
    if snapshot_rows>len(truth["rows"]):
        raise RuntimeError(f"V7 snapshot rows {snapshot_rows} exceed current truth {len(truth['rows'])}")
    seg=expand_truth(truth["rows"][:snapshot_rows])
    vp=v7["oof_predictions"]
    if len(seg)!=len(vp):
        raise RuntimeError(f"segment mismatch {len(seg)} != {len(vp)}")
    for i,(a,b) in enumerate(zip(seg,vp)):
        if a["id"]!=b["id"] or a["group"]!=b["group"] or a["label"]!=int(b["label"]):
            raise RuntimeError(f"alignment mismatch {i}: {a} vs {b}")
        a["p_v7"]=float(b["v7_recipe_C_0p05"])

    A=json.loads((args.local/"index.json").read_text(encoding="utf-8"))
    B=json.loads((args.interval/"index.json").read_text(encoding="utf-8"))
    bm={r["source"]:r for r in B["rows"]}
    loo=json.loads(args.loo.read_text(encoding="utf-8"))
    choices={x["group"]:tuple(float(v) for v in x["params"]) for x in loo["choices"]}
    bysrc=defaultdict(list)
    for i,r in enumerate(seg):bysrc[r["source"]].append(i)

    # Build nextgen heldout keep plans using the group-specific parameters that
    # were selected without that group.
    ng_frac=np.zeros(len(seg),float)
    for r in A["rows"]:
        src=r["source"]
        if src not in bysrc:continue
        g=seg[bysrc[src][0]]["group"]
        alpha,beta,bias,cost,mink=choices[g]
        z1=np.load(args.local/r["file"]);z2=np.load(args.interval/bm[src]["file"])
        c=z1["centers"].astype(float);p1=z1["p_keep"].astype(float);p2=z2["p_keep"].astype(float)
        dur=float(z1["duration"]);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.0
        base=max(0.0,float(c[0]-stride/2))
        l1=logit(p1);l2=logit(p2);ctx=mov(l1,max(1,round(60.0/stride)))
        u=alpha*l1+(1-alpha)*l2+beta*(l1-ctx)+bias
        raw=select_segments(u,frame_s=stride,segment_cost=cost,min_keep_s=mink)
        keep=merge([[max(0.0,base+a),min(dur,base+b)] for a,b in raw if b>a])
        for i in bysrc[src]:
            q=seg[i];d=q["end"]-q["start"]
            ng_frac[i]=overlap(q["start"],q["end"],keep)/d

    v7_frac=np.asarray([1.0 if r["p_v7"]>=.5 else 0.0 for r in seg],float)
    groups=np.asarray([r["group"] for r in seg])
    base={"v7":stats(seg,v7_frac),"nextgen":stats(seg,ng_frac)}

    params=[(lo,hi) for lo in LO for hi in HI if lo<hi]
    def hybrid(lo,hi):
        out=ng_frac.copy()
        pv=np.asarray([r["p_v7"] for r in seg])
        out[pv<=lo]=0.0
        out[pv>=hi]=1.0
        return out

    # Global screen is upper-bound only.
    screen=[]
    for lo,hi in params:
        f=hybrid(lo,hi);m=stats(seg,f)
        if m["keep_recall"]>=args.keep_target and m["delete_recall"]>=args.delete_target:
            screen.append({"lo":lo,"hi":hi,**m})
    screen.sort(key=lambda x:(x["accuracy"],x["keep_recall"],x["delete_recall"]),reverse=True)

    # Strict group-LOO parameter selection.
    pred=np.zeros(len(seg),float);folds=[]
    for hold in sorted(set(groups.tolist())):
        tr=groups!=hold;te=~tr
        train_rows=[r for r,x in zip(seg,tr) if x]
        opts=[]
        for lo,hi in params:
            f=hybrid(lo,hi)
            m=stats(train_rows,f[tr])
            strict=(m["keep_recall"]>=.90 and m["delete_recall"]>=.80)
            opts.append((strict,m["accuracy"],m["keep_recall"],m["delete_recall"],lo,hi,m,f))
        stricts=[x for x in opts if x[0]]
        pool=stricts or [x for x in opts if x[2]>=args.keep_target] or opts
        best=max(pool,key=lambda x:(x[1],x[3],x[2]))
        _,_,_,_,lo,hi,tm,f=best
        pred[te]=f[te]
        held_rows=[r for r,x in zip(seg,te) if x]
        hm=stats(held_rows,pred[te])
        folds.append({"group":hold,"lo":lo,"hi":hi,"train":tm,"heldout":hm,"train_strict":bool(stricts)})
    nested=stats(seg,pred)

    # Disagreement diagnostics at p=.5 / nextgen majority.
    pv=np.asarray([r["p_v7"] for r in seg]);vh=pv>=.5;nh=ng_frac>=.5;y=np.asarray([r["label"] for r in seg],bool)
    disagree=vh!=nh
    diag={
      "segments":len(seg),
      "disagree_n":int(disagree.sum()),
      "disagree_fraction":float(disagree.mean()),
      "v7_right_nextgen_wrong":int(np.sum(disagree&(vh==y)&(nh!=y))),
      "nextgen_right_v7_wrong":int(np.sum(disagree&(nh==y)&(vh!=y))),
    }
    out={"schema":"asmr_nextgen_v7_hybrid_group_loo_v1","common_segments":len(seg),
         "baseline":base,"nested":nested,"nested_choices":folds,
         "screen_top":screen[:30],"disagreement":diag}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print("BASE",json.dumps(base,ensure_ascii=False))
    print("NESTED",json.dumps(nested,ensure_ascii=False))
    print("SCREEN",json.dumps(screen[:10],ensure_ascii=False))
    print("DISAGREE",json.dumps(diag,ensure_ascii=False))
if __name__=="__main__":main()
