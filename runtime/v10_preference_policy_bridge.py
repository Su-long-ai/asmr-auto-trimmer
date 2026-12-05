from __future__ import annotations
import hashlib,json,os,subprocess,tempfile
from pathlib import Path
from typing import Iterable

ROOT=Path(__file__).resolve().parent
WORKER=ROOT/"v10_preference_policy_worker.py"
CACHE_DIR=ROOT/".v10_preference_policy_cache"
CACHE_VERSION="v10_v9_veto_plus_machine_rescue_q091_v1"
from runtime_paths import worker_command

ASSETS=[
    ROOT/"runtime_paths.py",
    WORKER,
    ROOT/"v9_preference_veto_worker.py",
    ROOT/"fresh_preference_rescue_v10_machine.joblib",
    ROOT/"fresh_preference_ranker_final_v9_conditional.py",
    ROOT/"fresh_preference_ranker_final_v8_composite.py",
    ROOT/"fresh_preference_ranker_final_v7.joblib",
    ROOT/"stereo_semantic_gate_v4.py",
    ROOT/"stereo_pair_preference_head_v4_textonly.joblib",
]

def _command():
    return worker_command(
        WORKER,
        env_exe="ASMR_V10_WORKER_EXE",
        env_python="ASMR_V10_PYTHON",
        packaged_exe="ASMRV10Worker.exe",
    )

def run_hidden(*args,**kwargs):
    if os.name=="nt":
        kwargs.setdefault("creationflags",getattr(subprocess,"CREATE_NO_WINDOW",0x08000000))
        if "startupinfo" not in kwargs:
            si=subprocess.STARTUPINFO();si.dwFlags|=subprocess.STARTF_USESHOWWINDOW;si.wShowWindow=0
            kwargs["startupinfo"]=si
    return subprocess.run(*args,**kwargs)

def _edge_sha256(path:Path,chunk_bytes=1024*1024):
    path=Path(path);size=path.stat().st_size;h=hashlib.sha256()
    h.update(str(size).encode("ascii"));h.update(b"\0")
    with path.open("rb") as f:
        h.update(f.read(chunk_bytes))
        if size>chunk_bytes:
            f.seek(max(chunk_bytes,size-chunk_bytes));h.update(f.read(chunk_bytes))
    return h.hexdigest()

def _stamp_file(p:Path):
    p=Path(p);st=p.stat()
    return {"path":str(p.resolve()).lower(),"size":int(st.st_size),
            "mtime_ns":int(st.st_mtime_ns),"edge_sha256":_edge_sha256(p)}

def _asset_stamp():
    out=[_stamp_file(p) for p in ASSETS]
    command=_command(); executable=Path(command[0])
    if executable.is_file():
        out.append({"worker_runtime":_stamp_file(executable)})
    return out

def _cache_path(path:Path):
    path=Path(path).resolve();st=path.stat()
    payload={"v":CACHE_VERSION,"source":str(path).lower(),"size":int(st.st_size),
             "mtime_ns":int(st.st_mtime_ns),"assets":_asset_stamp()}
    key=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    return CACHE_DIR/f"{key}.json"

def _run_batch(paths:Iterable[Path],log=print):
    items=[str(Path(p).resolve()) for p in paths]
    if not items:return {}
    if not WORKER.exists():raise FileNotFoundError(f"V10 worker not found: {WORKER}")
    command=_command()
    fd,name=tempfile.mkstemp(prefix="asmr_v10_pref_",suffix=".json");os.close(fd);req=Path(name)
    try:
        req.write_text(json.dumps({"paths":items,"device":"cuda"},ensure_ascii=False),encoding="utf-8")
        env=os.environ.copy();env["PYTHONIOENCODING"]="utf-8";env["HF_HUB_OFFLINE"]="1";env["TRANSFORMERS_OFFLINE"]="1"
        env["PYTHONPATH"]=str(ROOT)+(os.pathsep+env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        log(f"V10 preference policy: GPU batch scan {len(items)} source(s)")
        q=run_hidden(command+[str(req)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                     text=True,encoding="utf-8",errors="replace",env=env,check=False)
        if q.returncode!=0:
            tail="\n".join(q.stderr.splitlines()[-12:])
            raise RuntimeError(f"V10 preference worker exit={q.returncode}: {tail}")
        marker="__V10_JSON__";payload=None
        for line in reversed(q.stdout.splitlines()):
            if line.startswith(marker):
                payload=line[len(marker):];break
        if payload is None:
            raise RuntimeError("V10 preference worker result marker missing: "+repr(q.stdout[-800:]))
        try:raw=json.loads(payload)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"V10 preference worker invalid marked JSON: {payload[:500]!r}") from exc
        out={}
        for source in items:
            item=raw.get(source)
            if item is None:
                lo=source.lower();item=next((v for k,v in raw.items() if k.lower()==lo),None)
            if not isinstance(item,dict):
                log(f"V10 preference: missing result, fail-open: {source}");continue
            if item.get("decision")=="ERROR":
                log(f"V10 preference: failed open: {source}: {item.get('error','unknown')}");continue
            out[source]=item
        return out
    finally:
        req.unlink(missing_ok=True)

def evaluate_batch_cached(paths:Iterable[Path],log=print):
    paths=[Path(p).resolve() for p in paths]
    out={};missing=[];hits=0
    for path in paths:
        cp=_cache_path(path)
        try:
            item=json.loads(cp.read_text(encoding="utf-8"))
            if isinstance(item,dict) and item.get("decision")!="ERROR":
                out[str(path)]=item;hits+=1;continue
        except Exception:pass
        missing.append(path)
    if hits:log(f"V10 preference policy: cache hit {hits}/{len(paths)}")
    if missing:
        fresh=_run_batch(missing,log);out.update(fresh);CACHE_DIR.mkdir(parents=True,exist_ok=True)
        for path in missing:
            item=fresh.get(str(path))
            if isinstance(item,dict):
                try:_cache_path(path).write_text(json.dumps(item,ensure_ascii=False),encoding="utf-8")
                except Exception:pass
    return out
