from __future__ import annotations
import argparse,json,sys,time,subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path:sys.path.insert(0,str(LEGACY))
import v12_stereo_asym_veto as v12
import v12_temporal_pair_veto_research as v13

V13_F1=0.0022
V13_F2=-2.8

def merge(spans):
    xs=sorted([[float(a),float(b)] for a,b in spans if float(b)>float(a)])
    out=[]
    for a,b in xs:
        if not out or a>out[-1][1]+1e-7:out.append([a,b])
        else:out[-1][1]=max(out[-1][1],b)
    return out

def subtract(keep,cuts):
    cuts=merge(cuts);out=[]
    for a,b in merge(keep):
        parts=[[a,b]]
        for x,z in cuts:
            nxt=[]
            for p,q in parts:
                if z<=p+1e-9 or x>=q-1e-9:
                    nxt.append([p,q]);continue
                if x>p+1e-9:nxt.append([p,min(x,q)])
                if z<q-1e-9:nxt.append([max(z,p),q])
            parts=nxt
            if not parts:break
        out.extend(parts)
    return merge(out)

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

def score_one(r):
    src=r["source"];a=float(r["start"]);b=float(r["end"])
    w=v12._decode_stereo(src,a,b)
    lm,lcv,lfcv=v12._channel_stats(w[0])
    rm,rcv,rfcv=v12._channel_stats(w[1])
    qflux=float(lfcv if lm<=rm else rfcv)
    gap=float(abs(lcv-rcv))
    fire12=bool(qflux>=v12.QFLUX_THRESHOLD and gap>=v12.RMS_CV_GAP_THRESHOLD)
    L=v13._rms_summary(w[0]);R=v13._rms_summary(w[1])
    quiet,loud=(L,R) if L["rms_mean"]<=R["rms_mean"] else (R,L)
    f1=float(quiet["dlog_pos_p95"]-loud["dlog_pos_p95"])
    f2=float(quiet["rms_p95_p50"]-loud["rms_p95_p50"])
    fire13=bool((not fire12) and f1>=V13_F1 and f2<=V13_F2)
    return {**r,
      "v12_qflux":qflux,"v12_gap":gap,"v12_fire":fire12,
      "v13_f1":f1,"v13_f2":f2,"v13_fire":fire13,
    }

def metrics(seg,plans):
    kt=dt=kc=dc=0.0
    groups=defaultdict(lambda:[0.0,0.0,0.0,0.0])
    rows=[]
    for r in seg:
        d=r["end"]-r["start"]
        f=overlap(r["start"],r["end"],plans.get(r["source"],[]))/d
        if r["label"]==1:
            kt+=d;kc+=d*f;groups[r["group"]][0]+=d;groups[r["group"]][2]+=d*f
        else:
            dt+=d;dc+=d*(1-f);groups[r["group"]][1]+=d;groups[r["group"]][3]+=d*(1-f)
        rows.append({**r,"keep_fraction":f})
    out={"accuracy":(kc+dc)/(kt+dt),"keep_recall":kc/kt,"delete_recall":dc/dt,
         "keep_s":kt,"delete_s":dt,"correct_keep_s":kc,"correct_delete_s":dc}
    gm={}
    for g,(a,b,c,d) in groups.items():
        gm[g]={"keep_s":a,"delete_s":b,"correct_keep_s":c,"correct_delete_s":d,
               "accuracy":(c+d)/(a+b) if a+b else None,
               "keep_recall":c/a if a else None,"delete_recall":d/b if b else None}
    return out,gm,rows

def bootstrap(groups,n=50000):
    M=np.asarray([[m["keep_s"],m["delete_s"],m["correct_keep_s"],m["correct_delete_s"]] for m in groups.values()],float)
    rng=np.random.default_rng(20261212);V=np.empty((n,3),float)
    for i in range(n):
        ix=rng.integers(0,len(M),size=len(M));kt,dt,kc,dc=M[ix].sum(0)
        V[i]=[(kc+dc)/(kt+dt),kc/kt if kt else np.nan,dc/dt if dt else np.nan]
    ci={}
    for name,z in zip(("accuracy","keep_recall","delete_recall"),V.T):
        ci[name]={"p2_5":float(np.nanquantile(z,.025)),"p50":float(np.nanquantile(z,.5)),"p97_5":float(np.nanquantile(z,.975))}
    return {"replicates":n,"cluster":"album_group","ci95":ci,
      "pass_rates":{"accuracy_ge_0_85":float(np.mean(V[:,0]>=.85)),
                    "keep_ge_0_90":float(np.mean(V[:,1]>=.90)),
                    "delete_ge_0_80":float(np.mean(V[:,2]>=.80)),
                    "all_three":float(np.mean((V[:,0]>=.85)&(V[:,1]>=.90)&(V[:,2]>=.80)))}}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--truth",type=Path,required=True)
    ap.add_argument("--candidates",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=8)
    args=ap.parse_args();t0=time.time()
    truth=json.loads(args.truth.read_text(encoding="utf-8-sig"))
    seg=expand(truth["rows"])
    cand=json.loads(args.candidates.read_text(encoding="utf-8"))
    windows=list(cand["windows"])

    # Use the exact strict-OOF nextgen keep geometry that produced the
    # candidate windows. Never mix it with a full-fit/frozen candidate.
    plans={
        r["source"]:merge(r.get("keep",[]))
        for r in cand.get("sources_detail",[])
    }
    missing=sorted(set(r["source"] for r in seg)-set(plans))
    if missing:raise RuntimeError(f"missing nextgen plans for {len(missing)} sources: {missing[:3]}")

    print(f"scoring {len(windows)} actual residual windows with workers={args.workers}",flush=True)
    scored=[]
    with ThreadPoolExecutor(max_workers=max(1,args.workers)) as ex:
        for i,r in enumerate(ex.map(score_one,windows),1):
            scored.append(r)
            if i%100==0 or i==len(windows):
                print(f"scored {i}/{len(windows)} v12={sum(x['v12_fire'] for x in scored)} v13={sum(x['v13_fire'] for x in scored)}",flush=True)

    cuts12=defaultdict(list);cuts13=defaultdict(list)
    for r in scored:
        if r["v12_fire"]:cuts12[r["source"]].append([r["start"],r["end"]])
        if r["v13_fire"]:cuts13[r["source"]].append([r["start"],r["end"]])

    policies={
      "nextgen":{s:merge(k) for s,k in plans.items()},
      "nextgen_v12":{s:subtract(k,cuts12.get(s,[])) for s,k in plans.items()},
      "nextgen_v13":{s:subtract(k,cuts13.get(s,[])) for s,k in plans.items()},
      "nextgen_v12_v13":{s:subtract(k,cuts12.get(s,[])+cuts13.get(s,[])) for s,k in plans.items()},
    }
    results={};group_maps={};eval_rows={}
    for name,p in policies.items():
        m,g,r=metrics(seg,p);results[name]=m;group_maps[name]=g;eval_rows[name]=r
    out={"schema":"asmr_nextgen_actual_residual_guard_eval_v1",
         "authority":"RUNTIME_GEOMETRY_ACTUAL_AUDIO_GUARD_AUDIT",
         "candidate_schema":cand.get("schema"),
         "scope":"Fixed nextgen keep spans -> production 12s/6s/phase3 windows fully contained -> strict album-LOO V7 p>=0.5 -> fixed V12 then fixed V13 -> subtract fired windows",
         "thresholds":{"v12_qflux_ge":v12.QFLUX_THRESHOLD,"v12_gap_ge":v12.RMS_CV_GAP_THRESHOLD,
                       "v13_f1_ge":V13_F1,"v13_f2_le":V13_F2},
         "windows":{"scored":len(scored),"v12_fires":sum(x["v12_fire"] for x in scored),
                    "v13_fires":sum(x["v13_fire"] for x in scored),
                    "any_fires":sum(x["v12_fire"] or x["v13_fire"] for x in scored)},
         "metrics":results,
         "bootstrap":{name:bootstrap(group_maps[name]) for name in policies},
         "cuts":{"v12":{s:merge(x) for s,x in cuts12.items()},"v13":{s:merge(x) for s,x in cuts13.items()}},
         "scored_windows":scored,
         "elapsed_s":time.time()-t0}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print("RESULTS",json.dumps(results,ensure_ascii=False,indent=2),flush=True)
    print("FIRES",json.dumps(out["windows"],ensure_ascii=False),flush=True)
    print("PASS",json.dumps({k:v["pass_rates"] for k,v in out["bootstrap"].items()},ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__":main()
