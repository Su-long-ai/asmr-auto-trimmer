from __future__ import annotations
import json,os,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(r"D:\ASMR\_CURRENT_ASMR_PROJECT\release\asmr-auto-trimmer-v070-candidate")
R=ROOT/"runtime"
if str(R) not in sys.path:sys.path.insert(0,str(R))
import asmr_batch_trim as ab
from virtual_timeline import apply_keep_crossfade
bench=Path(r"D:\ASMR\_V074_SPEED_FINAL_FRESH_20261211")
rp=next(bench.glob("*_report.json"));old=json.loads(rp.read_text(encoding="utf-8"))
src=Path(old["source"])
fixture=Path(r"D:\ASMR\_10X_CANDIDATE_SHADOW\pre_postaudit_16k.flac")
print("fixture_exists",fixture.exists(),flush=True)
t=time.perf_counter();sa=ab.decode_analysis(src);d1=time.perf_counter()-t
t=time.perf_counter();va=apply_keep_crossfade(sa,old["keep"],ab.SR_ANALYSIS,xfade=ab.XFADE);b=time.perf_counter()-t
del sa
t=time.perf_counter();fa=ab.decode_analysis(fixture);d2=time.perf_counter()-t
n=min(len(va),len(fa));e=np.abs(va[:n]-fa[:n])
# Candidate quantizations useful for reproducing FLAC/PCM behavior.
tests={}
for bits in (16,24):
    scale=float(2**(bits-1))
    q=np.round(np.clip(va,-1,1-1/scale)*scale)/scale
    ee=np.abs(q[:n]-fa[:n])
    tests[str(bits)]={"mae":float(ee.mean()),"p99":float(np.quantile(ee,.99)),"max":float(ee.max())}
res={"source_decode_s":d1,"virtual_build_s":b,"fixture_decode_s":d2,
     "len_virtual":len(va),"len_fixture":len(fa),"delta":len(va)-len(fa),
     "raw":{"mae":float(e.mean()),"p99":float(np.quantile(e,.99)),"max":float(e.max())},
     "quantized":tests}
print(json.dumps(res,indent=2),flush=True)
