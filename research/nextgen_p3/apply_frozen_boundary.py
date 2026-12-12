from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path

REPO=Path(__file__).resolve().parents[2]
P3=REPO/"research"/"nextgen_p3"
if str(P3) not in sys.path:sys.path.insert(0,str(P3))
from boundary_adapter import refine_keep_plan,BoundaryAdapterConfig

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--candidate",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--edge-context",type=float,default=6.0)
    ap.add_argument("--min-delete",type=float,default=.75)
    args=ap.parse_args()
    doc=json.loads(args.candidate.read_text(encoding="utf-8"))
    srcs=doc["sources"]
    cfg=BoundaryAdapterConfig(edge_context_s=args.edge_context,min_delete_s=args.min_delete)
    out_sources={};details={};rows=[];t0=time.time()
    for i,(src,plan) in enumerate(srcs.items(),1):
        r=refine_keep_plan(Path(src),plan.get("keep") or [],cfg)
        refined=r["refined_keep"]
        coarse=r["coarse_keep"]
        rescued=sum(float(x.get("rescued_s",0) or 0) for x in r["details"])
        changed=sum(1 for x in r["details"] if x["proposal"]!=x["original"])
        out_sources[src]={"keep":refined,"duration_s":r["duration"]}
        details[src]={
            "coarse_keep":coarse,
            "coarse_cuts":r["coarse_cuts"],
            "refined_cuts":r["refined_cuts"],
            "refined_keep":refined,
            "rescued_s":rescued,
            "changed_cuts":changed,
            "details":r["details"],
            "raw_frame_timing":r["raw_frame_timing"],
        }
        rows.append((rescued,changed))
        if i%10==0 or i==len(srcs):
            print(f"{i}/{len(srcs)} rescued={sum(x[0] for x in rows):.3f}s changed={sum(x[1] for x in rows)} elapsed={time.time()-t0:.1f}s",flush=True)
    out={
      "schema":"asmr_nextgen_p3_boundary_refined_candidate_v1",
      "base_candidate":str(args.candidate),
      "config":{"edge_context_s":cfg.edge_context_s,"min_delete_s":cfg.min_delete_s},
      "sources":out_sources,
      "boundary_details":details,
      "summary":{
        "source_count":len(srcs),
        "rescued_s":sum(x[0] for x in rows),
        "changed_cuts":sum(x[1] for x in rows),
        "elapsed_s":time.time()-t0,
      }
    }
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(out["summary"],indent=2))
if __name__=="__main__":main()
