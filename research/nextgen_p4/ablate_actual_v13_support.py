from __future__ import annotations
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np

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
                if z<=p+1e-9 or x>=q-1e-9:nxt.append([p,q]);continue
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
        base={"id":r["id"],"group":r.get("group",""),"source":r["source"]}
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

def eval_policy(seg,plans):
    kt=dt=kc=dc=0.0;gm=defaultdict(lambda:[0.,0.,0.,0.])
    for r in seg:
        d=r["end"]-r["start"];f=overlap(r["start"],r["end"],plans.get(r["source"],[]))/d
        if r["label"]==1:kt+=d;kc+=d*f;gm[r["group"]][0]+=d;gm[r["group"]][2]+=d*f
        else:dt+=d;dc+=d*(1-f);gm[r["group"]][1]+=d;gm[r["group"]][3]+=d*(1-f)
    m={"accuracy":(kc+dc)/(kt+dt),"keep_recall":kc/kt,"delete_recall":dc/dt,
       "keep_s":kt,"delete_s":dt,"correct_keep_s":kc,"correct_delete_s":dc}
    groups={g:{"keep_s":x[0],"delete_s":x[1],"correct_keep_s":x[2],"correct_delete_s":x[3]} for g,x in gm.items()}
    return m,groups

def bootstrap(groups,n=50000):
    M=np.asarray([[x["keep_s"],x["delete_s"],x["correct_keep_s"],x["correct_delete_s"]] for x in groups.values()],float)
    rng=np.random.default_rng(20261212);V=np.empty((n,3))
    for i in range(n):
        ix=rng.integers(0,len(M),len(M));kt,dt,kc,dc=M[ix].sum(0)
        V[i]=[(kc+dc)/(kt+dt),kc/kt if kt else np.nan,dc/dt if dt else np.nan]
    return {"accuracy_ge_0_85":float(np.mean(V[:,0]>=.85)),
            "keep_ge_0_90":float(np.mean(V[:,1]>=.90)),
            "delete_ge_0_80":float(np.mean(V[:,2]>=.80)),
            "all_three":float(np.mean((V[:,0]>=.85)&(V[:,1]>=.90)&(V[:,2]>=.80)))}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--truth",type=Path,required=True)
    ap.add_argument("--candidates",type=Path,required=True)
    ap.add_argument("--eval",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()

    truth=json.loads(args.truth.read_text(encoding="utf-8-sig"))
    seg=expand(truth["rows"])
    cand=json.loads(args.candidates.read_text(encoding="utf-8"))
    ev=json.loads(args.eval.read_text(encoding="utf-8"))
    plans={r["source"]:merge(r["keep"]) for r in cand["sources_detail"]}
    rows=ev["scored_windows"]

    cuts12=defaultdict(list);fires13=defaultdict(list)
    for r in rows:
        if r["v12_fire"]:cuts12[r["source"]].append([r["start"],r["end"]])
        if r["v13_fire"]:fires13[r["source"]].append([r["start"],r["end"]])

    supported_union=defaultdict(list);consensus=defaultdict(list)
    support_rows=[]
    for src,fs in fires13.items():
        fs=sorted(fs)
        supported=set()
        for i in range(len(fs)-1):
            a,b=fs[i];c,d=fs[i+1]
            if abs(c-a-6.0)<=1e-6 and c<b-1e-7:
                supported.add(i);supported.add(i+1)
                consensus[src].append([c,min(b,d)])
                support_rows.append({"source":src,"left":fs[i],"right":fs[i+1],"overlap":[c,min(b,d)]})
        for i in sorted(supported):supported_union[src].append(fs[i])

    policies={}
    policies["nextgen"]=plans
    policies["v12"]={s:subtract(k,cuts12.get(s,[])) for s,k in plans.items()}
    policies["v12_v13_all"]={s:subtract(k,cuts12.get(s,[])+fires13.get(s,[])) for s,k in plans.items()}
    policies["v12_v13_supported_union"]={s:subtract(k,cuts12.get(s,[])+supported_union.get(s,[])) for s,k in plans.items()}
    policies["v12_v13_consensus_overlap"]={s:subtract(k,cuts12.get(s,[])+consensus.get(s,[])) for s,k in plans.items()}

    results={};passes={}
    for name,p in policies.items():
        m,g=eval_policy(seg,p);results[name]=m;passes[name]=bootstrap(g)
    out={"schema":"asmr_nextgen_actual_v13_support_ablation_v1",
         "authority":"RUNTIME_GEOMETRY_STRUCTURAL_SUPPORT_ABLATION",
         "counts":{"v12_fires":sum(len(x) for x in cuts12.values()),
                   "v13_fires":sum(len(x) for x in fires13.values()),
                   "v13_supported_windows":sum(len(x) for x in supported_union.values()),
                   "v13_consensus_regions":sum(len(x) for x in consensus.values())},
         "results":results,"bootstrap_pass_rates":passes,"support_pairs":support_rows}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(out,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
