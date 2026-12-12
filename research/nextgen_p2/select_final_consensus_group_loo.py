from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np

LO=(0.01,0.03,0.05,0.1,0.2,0.3,0.4)
HI=(0.6,0.7,0.8,0.9,0.95,0.97,0.99)
FLOOR=(0.0,0.05,0.1,0.2,0.25,0.5,0.75)

def metrics(rows,frac,mask=None):
    if mask is None:mask=np.ones(len(rows),bool)
    kt=dt=kc=dc=0.0
    for r,f,use in zip(rows,frac,mask):
        if not use:continue
        d=float(r["end"])-float(r["start"])
        if int(r["label"])==1:kt+=d;kc+=d*f
        else:dt+=d;dc+=d*(1-f)
    return {"accuracy":(kc+dc)/(kt+dt) if kt+dt else None,
            "keep_recall":kc/kt if kt else None,
            "delete_recall":dc/dt if dt else None,
            "keep_s":kt,"delete_s":dt,"correct_keep_s":kc,"correct_delete_s":dc}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--keep-min",type=float,default=.90)
    ap.add_argument("--delete-min",type=float,default=.80)
    ap.add_argument("--bootstrap",type=int,default=50000)
    args=ap.parse_args()

    j=json.loads(args.source.read_text(encoding="utf-8"));rows=j["rows"];n=len(rows)
    g=np.asarray([r["group"] for r in rows])
    pv=np.asarray([float(r["p_v7"]) for r in rows])
    ng=np.asarray([float(r["nextgen_keep_fraction"]) for r in rows])
    guard=np.asarray([bool(r["v13_fire"]) or bool(r["v12_fire"]) for r in rows],bool)
    params=[(lo,hi,fl) for lo in LO for hi in HI if lo<hi for fl in FLOOR]

    cache={}
    for par in params:
        lo,hi,fl=par
        q=ng.copy();q[pv<=lo]=0.0;q[(pv>=hi)&(ng>=fl)]=1.0;q[guard]=0.0
        cache[par]=q

    pred=np.zeros(n,float);choices=[]
    for hold in sorted(set(g.tolist())):
        tr=g!=hold;te=~tr;opts=[]
        for par,q in cache.items():
            m=metrics(rows,q,tr)
            strict=(m["keep_recall"] is not None and m["delete_recall"] is not None
                    and m["keep_recall"]>=args.keep_min and m["delete_recall"]>=args.delete_min)
            opts.append((strict,m["accuracy"],min(m["keep_recall"],m["delete_recall"]),m["delete_recall"],par,m,q))
        stricts=[x for x in opts if x[0]]
        pool=stricts or [x for x in opts if x[5]["keep_recall"] is not None and x[5]["keep_recall"]>=args.keep_min] or opts
        best=max(pool,key=lambda x:(x[1],x[2],x[3],-x[4][2]))
        _,_,_,_,par,tm,q=best;pred[te]=q[te]
        choices.append({"group":hold,"lo":par[0],"hi":par[1],"floor":par[2],
                        "train":tm,"heldout":metrics(rows,pred,te),"train_strict":bool(stricts)})

    overall=metrics(rows,pred)
    groups={}
    for gg in sorted(set(g.tolist())):
        ix=g==gg;groups[gg]=metrics(rows,pred,ix)

    # How often each parameter was selected.
    freq={}
    for c in choices:
        k=f"{c['lo']}|{c['hi']}|{c['floor']}";freq[k]=freq.get(k,0)+1
    freq=sorted(({"params":k,"count":v} for k,v in freq.items()),key=lambda x:(-x["count"],x["params"]))

    # Current full-data screen is diagnostic only.
    screen=[]
    for par,q in cache.items():
        m=metrics(rows,q)
        if m["keep_recall"]>=args.keep_min and m["delete_recall"]>=args.delete_min:
            screen.append({"lo":par[0],"hi":par[1],"floor":par[2],**m})
    screen.sort(key=lambda x:(x["accuracy"],min(x["keep_recall"],x["delete_recall"]),x["delete_recall"]),reverse=True)

    S=np.asarray([[v["keep_s"],v["delete_s"],v["correct_keep_s"],v["correct_delete_s"]] for v in groups.values()],float)
    rng=np.random.default_rng(20261212);ix=rng.integers(0,len(S),size=(args.bootstrap,len(S)));ss=S[ix].sum(axis=1)
    V=np.c_[(ss[:,2]+ss[:,3])/(ss[:,0]+ss[:,1]),
            np.divide(ss[:,2],ss[:,0],out=np.full(args.bootstrap,np.nan),where=ss[:,0]>0),
            np.divide(ss[:,3],ss[:,1],out=np.full(args.bootstrap,np.nan),where=ss[:,1]>0)]
    ci={k:{"p2_5":float(np.nanquantile(z,.025)),"p50":float(np.nanquantile(z,.5)),"p97_5":float(np.nanquantile(z,.975))}
        for k,z in zip(("accuracy","keep_recall","delete_recall"),V.T)}
    passes={"accuracy_ge_0_85":float(np.mean(V[:,0]>=.85)),
            "keep_ge_0_90":float(np.mean(V[:,1]>=.90)),
            "delete_ge_0_80":float(np.mean(V[:,2]>=.80)),
            "all_three":float(np.mean((V[:,0]>=.85)&(V[:,1]>=.90)&(V[:,2]>=.80)))}

    out={"schema":"asmr_nextgen_final_consensus_group_loo_v1",
         "authority":"STRICT_OUTER_ALBUM_GROUP_LOO_FINAL_SYSTEM_WITH_CONSENSUS",
         "constraints":{"keep_min":args.keep_min,"delete_min":args.delete_min},
         "overall":overall,"choices":choices,"parameter_frequency":freq,"screen_top":screen[:30],
         "bootstrap":{"replicates":args.bootstrap,"cluster":"album_group","ci95":ci,"pass_rates":passes},
         "groups_final":groups}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print("OVERALL",json.dumps(overall,ensure_ascii=False))
    print("FREQ",json.dumps(freq[:10],ensure_ascii=False))
    print("BOOT",json.dumps(out["bootstrap"],ensure_ascii=False))
if __name__=="__main__":main()
