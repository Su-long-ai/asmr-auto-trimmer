from __future__ import annotations
import json,os,sys,time
from pathlib import Path
import numpy as np

ROOT=Path(r"D:\ASMR\_CURRENT_ASMR_PROJECT\release\asmr-auto-trimmer-v070-candidate")
R=ROOT/"runtime"
if str(R) not in sys.path:sys.path.insert(0,str(R))

# Mirror launcher injection for direct benchmark execution.
local=os.environ.get("LOCALAPPDATA")
if local:
    prof=Path(local)/"ASMR-Auto-Trimmer"/"reuse-profile.env"
    if prof.is_file():
        for raw in prof.read_text(encoding="utf-8-sig").splitlines():
            line=raw.strip()
            if not line or line.startswith("#") or "=" not in line:continue
            k,v=line.split("=",1);k=k.strip();v=v.strip().strip('"')
            if k and v:os.environ.setdefault(k,v)

import asmr_batch_trim as ab
from asmr_post_audit import PostAuditor
from virtual_timeline import apply_keep_crossfade

bench=Path(r"D:\ASMR\_V074_SPEED_FINAL_FRESH_20261211")
rp=next(bench.glob("*_report.json"))
old=json.loads(rp.read_text(encoding="utf-8"))
src=Path(old["source"])

t0=time.perf_counter()
source_audio=ab.decode_analysis(src)
decode_s=time.perf_counter()-t0
t0=time.perf_counter()
first=apply_keep_crossfade(source_audio,old["keep"],ab.SR_ANALYSIS,xfade=ab.XFADE)
first_build_s=time.perf_counter()-t0
del source_audio

print("FIRST",json.dumps({
 "duration_s":len(first)/ab.SR_ANALYSIS,
 "decode_s":decode_s,"build_s":first_build_s,
 "old_keep":len(old["keep"]),
},ensure_ascii=False),flush=True)

aud=PostAuditor(print)
t0=time.perf_counter()
z=aud.audit_long_standard_audio(src,first)
wall=time.perf_counter()-t0

oldp=old["post_audit"]
def geom(a,b):
    if len(a)!=len(b):
        return {"count_a":len(a),"count_b":len(b),"max_abs":None}
    vals=[abs(float(x)-float(y)) for p,q in zip(a,b) for x,y in zip(p,q)]
    return {"count_a":len(a),"count_b":len(b),"max_abs":max(vals) if vals else 0.0}

summary={
 "wall_s":wall,
 "first_duration_s":len(first)/ab.SR_ANALYSIS,
 "virtual_post_duration_s":len(z.get("audio",[]))/ab.SR_ANALYSIS,
 "old_speech_removed":float(oldp.get("speech_removed_seconds",0)),
 "new_speech_removed":float(z.get("speech_removed_seconds",0)),
 "old_join_removed":float(oldp.get("join_removed_seconds",0)),
 "new_join_removed":float(z.get("join_removed_seconds",0)),
 "speech_removed_delta":float(z.get("speech_removed_seconds",0))-float(oldp.get("speech_removed_seconds",0)),
 "join_removed_delta":float(z.get("join_removed_seconds",0))-float(oldp.get("join_removed_seconds",0)),
 "speech_cut_geometry":geom(oldp.get("cuts",[]),z.get("cuts",[])),
 "old_converged":bool(oldp.get("converged")),
 "new_converged":bool(z.get("converged")),
 "stages":len(z.get("stages",[])),
 "timing":z.get("timing_seconds",{}),
}
out=Path(r"D:\ASMR\_10X_CANDIDATE_SHADOW\virtual_long_audit_parity_v1.json")
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
print("SUMMARY",json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
if summary["speech_cut_geometry"]["max_abs"] not in (0,0.0):
    raise SystemExit(2)
if abs(summary["speech_removed_delta"])>1e-6:
    raise SystemExit(3)
