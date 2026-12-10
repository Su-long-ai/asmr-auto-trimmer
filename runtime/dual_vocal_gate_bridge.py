from __future__ import annotations
import hashlib, json, os, subprocess, tempfile
from pathlib import Path
from typing import Iterable

ROOT=Path(__file__).resolve().parent
from runtime_paths import model_root, python_runtime, worker_command
PYTHON = python_runtime("ASMR_DUAL_VOCAL_PYTHON")
WORKER=ROOT/"dual_vocal_gate_worker.py"


def _worker_command():
    return worker_command(
        WORKER,
        env_exe="ASMR_DUAL_VOCAL_WORKER_EXE",
        env_python="ASMR_DUAL_VOCAL_PYTHON",
    )
CACHE_DIR=ROOT/".dual_vocal_gate_cache"
CACHE_VERSION="dual_vocal_audioonly_prefilter_batch2_boundary_v8_runtime_decoupled"

def run_hidden(*args,**kwargs):
    if os.name=="nt":
        kwargs.setdefault("creationflags",getattr(subprocess,"CREATE_NO_WINDOW",0x08000000))
        if "startupinfo" not in kwargs:
            si=subprocess.STARTUPINFO(); si.dwFlags|=subprocess.STARTF_USESHOWWINDOW; si.wShowWindow=0
            kwargs["startupinfo"]=si
    return subprocess.run(*args,**kwargs)

def _asset_stamp():
    commercial=ROOT/"external"/"vocalburst_x3"/"commercial"
    paths=[
        WORKER,
        ROOT/"runtime_paths.py",
        model_root()/"vocal_burst_detector_v2"/"vocal_burst_mlp_v2.pt",
        model_root()/"voiceclap_commercial"/"config.json",
        model_root()/"voiceclap_commercial"/"model.safetensors",
        ROOT/"external"/"yamnet"/"yamnet.onnx",
        ROOT/"external"/"yamnet"/"yamnet_class_map.csv",
        ROOT/"voiceclap_audio_only.py",
        ROOT/"external"/"vocalburst_x3"/"commercial"/"bs_vcsmall.py",
        ROOT/"external"/"vocalburst_x3"/"production"/"bs_score.py",
        *sorted(commercial.glob("vocal_burst_mlp_prod_s*.pt")),
    ]
    command=_worker_command()
    runtime=Path(command[0])
    if runtime.is_file():
        paths.append(runtime)
    out=[]
    for p in paths:
        try:
            st=p.stat(); out.append((str(p),int(st.st_size),int(st.st_mtime_ns)))
        except Exception:
            out.append((str(p),None,None))
    return out

def _cache_path(path:Path)->Path:
    path=Path(path).resolve(); st=path.stat()
    payload={
        "v":CACHE_VERSION,"source":str(path).lower(),
        "size":int(st.st_size),"mtime_ns":int(st.st_mtime_ns),
        "backend_request":os.environ.get(
            "ASMR_DUAL_VOICECLAP_BACKEND","auto"
        ).strip().lower(),
        "assets":_asset_stamp(),
    }
    key=hashlib.sha256(json.dumps(payload,sort_keys=True).encode("utf-8")).hexdigest()
    return CACHE_DIR/f"{key}.json"

def _run_batch(paths:Iterable[Path],log=print)->dict[str,dict]:
    items=[str(Path(p).resolve()) for p in paths]
    if not items: return {}
    if not WORKER.exists(): raise FileNotFoundError(f"dual vocal worker not found: {WORKER}")
    fd,name=tempfile.mkstemp(prefix="asmr_dual_vocal_",suffix=".json"); os.close(fd)
    req=Path(name)
    try:
        req.write_text(json.dumps({"paths":items},ensure_ascii=False),encoding="utf-8")
        env=os.environ.copy(); env["PYTHONIOENCODING"]="utf-8"; env["HF_HUB_OFFLINE"]="1"; env["TRANSFORMERS_OFFLINE"]="1"
        env["HF_HUB_DISABLE_PROGRESS_BARS"]="1"
        env["TRANSFORMERS_VERBOSITY"]="error"
        env["TOKENIZERS_PARALLELISM"]="false"
        q=run_hidden(_worker_command()+[str(req)],
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
            encoding="utf-8",errors="replace",env=env,check=False)
        if q.returncode!=0:
            tail="\n".join(q.stderr.splitlines()[-12:])
            raise RuntimeError(f"dual vocal worker exit={q.returncode}: {tail}")
        try: raw=json.loads(q.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"dual vocal worker invalid JSON: {q.stdout[:500]!r}") from exc
        out={}
        for source in items:
            item=raw.get(source)
            if item is None:
                low=source.lower()
                for k,v in raw.items():
                    if k.lower()==low: item=v; break
            if not isinstance(item,dict):
                log(f"dual vocal: 单文件结果缺失，跳过: {source}"); continue
            if item.get("decision")=="ERROR":
                log(f"dual vocal: 单文件失败，跳过: {source}: {item.get('error','unknown')}"); continue
            out[source]=item
        return out
    finally:
        try: req.unlink(missing_ok=True)
        except Exception: pass

def evaluate_batch_cached(paths:Iterable[Path],log=print)->dict[str,dict]:
    paths=[Path(p).resolve() for p in paths]
    out={}; missing=[]; hits=0
    for path in paths:
        cp=_cache_path(path)
        try:
            item=json.loads(cp.read_text(encoding="utf-8"))
            if isinstance(item,dict) and item.get("decision")!="ERROR":
                out[str(path)]=item; hits+=1; continue
        except Exception: pass
        missing.append(path)
    if hits: log(f"dual vocal gate: 缓存命中 {hits}/{len(paths)}")
    if missing:
        log(f"dual vocal gate: x3c + YAMNet 扫描 {len(missing)} 个成品")
        fresh=_run_batch(missing,log); out.update(fresh); CACHE_DIR.mkdir(parents=True,exist_ok=True)
        for path in missing:
            item=fresh.get(str(path))
            if not isinstance(item,dict): continue
            try: _cache_path(path).write_text(json.dumps(item,ensure_ascii=False),encoding="utf-8")
            except Exception: pass
    return out
