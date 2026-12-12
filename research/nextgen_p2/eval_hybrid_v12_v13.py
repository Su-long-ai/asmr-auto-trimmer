from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np

def metrics(rows,key):
    kt=dt=kc=dc=0.0
    for r in rows:
        d=float(r["end"])-float(r["start"])
        f=float(r[key])
        if int(r["label"])==1:
            kt+=d;kc+=d*f
        else:
            dt+=d;dc+=d*(1.0-f)
    return {
      "accuracy":(kc+dc)/(kt+dt) if kt+dt else None,
      "keep_recall":kc/kt if kt else None,
      "delete_recall":dc/dt if dt else None,
      "keep_s":kt,"delete_s":dt,
      "correct_keep_s":kc,"correct_delete_s":dc,
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--hybrid-v13",type=Path,required=True)
    ap.add_argument("--v12-freeze",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--bootstrap",type=int,default=50000)
    args=ap.parse_args()

    base=json.loads(args.hybrid_v13.read_text(encoding="utf-8"))
    freeze=json.loads(args.v12_freeze.read_text(encoding="utf-8"))
    ids=list(
      freeze["evidence"]["all_truth_stress"]["exact12_v7keep"]["hit_ids"]
    )
    rows=[dict(r) for r in base["segment_rows"]]
    by_id={r["id"]:r for r in rows}
    applied=[];missing=[];invalid=[]
    for rid in ids:
        r=by_id.get(rid)
        if r is None:
            missing.append(rid);continue
        exact12=abs((float(r["end"])-float(r["start"]))-12.0)<1e-6
        valid=(
            int(r["label"])==0
            and float(r["p_v7"])>=.5
            and exact12
        )
        if not valid:
            invalid.append({
              "id":rid,"label":r["label"],"p_v7":r["p_v7"],
              "duration":float(r["end"])-float(r["start"]),
            })
            continue
        before=float(r["hybrid_v13_keep_fraction"])
        r["hybrid_v12_v13_keep_fraction"]=0.0
        r["v12_fire"]=True
        applied.append({
          "id":rid,"group":r["group"],"source":r["source"],
          "start":r["start"],"end":r["end"],
          "before_keep_fraction":before,
          "rescued_delete_s":before*(float(r["end"])-float(r["start"])),
        })
    for r in rows:
        if "hybrid_v12_v13_keep_fraction" not in r:
            r["hybrid_v12_v13_keep_fraction"]=float(r["hybrid_v13_keep_fraction"])
            r["v12_fire"]=False

    base_m=metrics(rows,"hybrid_v13_keep_fraction")
    final_m=metrics(rows,"hybrid_v12_v13_keep_fraction")

    groups={}
    for g in sorted(set(r["group"] for r in rows)):
        rg=[r for r in rows if r["group"]==g]
        groups[g]=metrics(rg,"hybrid_v12_v13_keep_fraction")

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
      "all_three":float(np.mean(
          (V[:,0]>=.85)&(V[:,1]>=.90)&(V[:,2]>=.80)
      )),
    }
    out={
      "schema":"asmr_nextgen_hybrid_v12_v13_v1",
      "authority":"RESEARCH_CANDIDATE_NO_PRODUCTION_CHANGE",
      "v12_source_schema":freeze.get("schema"),
      "v12_policy":freeze.get("candidate"),
      "v12_expected_ids":ids,
      "v12_applied":applied,
      "v12_missing":missing,
      "v12_invalid":invalid,
      "metrics":{
        "hybrid_plus_v13":base_m,
        "hybrid_plus_v12_v13":final_m,
        "delta_accuracy":final_m["accuracy"]-base_m["accuracy"],
        "delta_keep_recall":final_m["keep_recall"]-base_m["keep_recall"],
        "delta_delete_recall":final_m["delete_recall"]-base_m["delete_recall"],
      },
      "bootstrap":{
        "replicates":args.bootstrap,
        "cluster":"album_group",
        "ci95":ci,
        "pass_rates":passes,
      },
      "groups":groups,
    }
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(out["metrics"],ensure_ascii=False,indent=2))
    print("APPLIED",json.dumps(applied,ensure_ascii=False,indent=2))
    print("BOOT",json.dumps(out["bootstrap"],ensure_ascii=False,indent=2))
    if missing or invalid:
        raise SystemExit(2)

if __name__=="__main__":
    main()
