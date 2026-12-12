from __future__ import annotations
import json,sys,time
from pathlib import Path
import numpy as np

ROOT=Path(r"D:\ASMR\_CURRENT_ASMR_PROJECT\release\asmr-auto-trimmer-v070-candidate")
R=ROOT/"runtime"
if str(R) not in sys.path:sys.path.insert(0,str(R))
import asmr_batch_trim as ab

src=Path(r"D:\ASMR\RJ300651\mp3\s51_17_omake_キャストコメント佐倉江美.mp3")
base=Path(r"D:\ASMR\_VIRTUAL_PROCESSOR_SMOKE")
normal=base/"normal";virt=base/"virtual"
normal.mkdir(parents=True,exist_ok=True);virt.mkdir(parents=True,exist_ok=True)

p=ab.Processor(print)
t=time.perf_counter();a=p.process(src,normal,mode="standard",artifact_base="smoke",virtual_mode=False);tn=time.perf_counter()-t
p2=ab.Processor(print)
t=time.perf_counter();b=p2.process(src,virt,mode="standard",artifact_base="smoke",virtual_mode=True);tv=time.perf_counter()-t
va=np.asarray(b["_virtual_audio"],np.float32)
out=Path(a["output"])
ra=ab.decode_analysis(out)

def max_geom(x,y):
    if len(x)!=len(y):return None
    return max([0.0]+[abs(float(a)-float(b)) for p,q in zip(x,y) for a,b in zip(p,q)])

n=min(len(ra),len(va))
err=np.abs(ra[:n]-va[:n]) if n else np.empty(0)
res={
 "normal_s":tn,"virtual_s":tv,
 "cuts_equal":a["cuts"]==b["cuts"],
 "keep_equal":a["keep"]==b["keep"],
 "cuts_max_abs":max_geom(a["cuts"],b["cuts"]),
 "keep_max_abs":max_geom(a["keep"],b["keep"]),
 "normal_duration_samples":len(ra),
 "virtual_duration_samples":len(va),
 "sample_delta":len(va)-len(ra),
 "mae":float(err.mean()) if len(err) else None,
 "p99":float(np.quantile(err,.99)) if len(err) else None,
 "max_abs":float(err.max()) if len(err) else None,
 "virtual_intermediate_exists":bool((virt/"smoke_trimmed.flac").exists() or (virt/"smoke_trimmed.wav").exists()),
 "normal_output":str(out),
}
(base/"parity.json").write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(res,ensure_ascii=False,indent=2))
if not res["cuts_equal"] or not res["keep_equal"] or res["virtual_intermediate_exists"]:
    raise SystemExit(2)
