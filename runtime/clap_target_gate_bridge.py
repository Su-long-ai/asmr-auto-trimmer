from __future__ import annotations
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

def run_hidden(*args, **kwargs):
    if os.name == "nt":
        kwargs.setdefault(
            "creationflags",
            getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
        if "startupinfo" not in kwargs:
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 0
            kwargs["startupinfo"] = si
    return subprocess.run(*args, **kwargs)

from runtime_paths import python_runtime, worker_command
GPU_PYTHON = python_runtime("ASMR_CLAP_PYTHON")
WORKER = Path(__file__).with_name("clap_target_gate_worker.py")


def _worker_command():
    return worker_command(
        WORKER,
        env_exe="ASMR_CLAP_WORKER_EXE",
        env_python="ASMR_CLAP_PYTHON",
    )
REFERENCE_BANK = Path(__file__).with_name("clap_reference_bank.npz")
CACHE_DIR = Path(__file__).with_name(".clap_cache")
CACHE_VERSION = "gate_gap_singledecode_v7_target_texture"
POST_CLEAN_GATE_CACHE_VERSION = "post_clean_gate_v1"


def _gate_cache_path(path: Path) -> Path:
    path=Path(path).resolve(); st=path.stat()
    worker_stat=WORKER.stat() if WORKER.exists() else None
    ref_stat=REFERENCE_BANK.stat() if REFERENCE_BANK.exists() else None
    payload={
        "v":POST_CLEAN_GATE_CACHE_VERSION,
        "source":str(path).lower(),
        "size":int(st.st_size),"mtime_ns":int(st.st_mtime_ns),
        "worker_size":int(worker_stat.st_size) if worker_stat else None,
        "worker_mtime_ns":int(worker_stat.st_mtime_ns) if worker_stat else None,
        "ref_size":int(ref_stat.st_size) if ref_stat else None,
        "ref_mtime_ns":int(ref_stat.st_mtime_ns) if ref_stat else None,
    }
    key=hashlib.sha256(json.dumps(payload,sort_keys=True).encode("utf-8")).hexdigest()
    return CACHE_DIR/f"postclean_{key}.json"


def _combined_cache_path(path: Path, aggressive: bool) -> Path:
    path=Path(path).resolve(); st=path.stat()
    worker_stat=WORKER.stat() if WORKER.exists() else None
    ref_stat=REFERENCE_BANK.stat() if REFERENCE_BANK.exists() else None
    payload={
        "v":CACHE_VERSION,
        "source":str(path).lower(),
        "size":int(st.st_size),"mtime_ns":int(st.st_mtime_ns),
        "aggressive":bool(aggressive),
        "worker_size":int(worker_stat.st_size) if worker_stat else None,
        "worker_mtime_ns":int(worker_stat.st_mtime_ns) if worker_stat else None,
        "ref_size":int(ref_stat.st_size) if ref_stat else None,
        "ref_mtime_ns":int(ref_stat.st_mtime_ns) if ref_stat else None,
    }
    key=hashlib.sha256(json.dumps(payload,sort_keys=True).encode("utf-8")).hexdigest()
    return CACHE_DIR/f"{key}.json"


def _run_batch(paths: Iterable[Path], mode: str, log=print) -> dict[str, dict]:
    items = [str(Path(p).resolve()) for p in paths]
    if not items:
        return {}
    if not WORKER.exists():
        raise FileNotFoundError(f"CLAP worker not found: {WORKER}")

    fd, request_name = tempfile.mkstemp(prefix="asmr_clap_gate_", suffix=".json")
    os.close(fd)
    request_path = Path(request_name)
    try:
        request_path.write_text(
            json.dumps({"paths": items, "mode": mode}, ensure_ascii=False),
            encoding="utf-8",
        )
        label = "轨内目标区间 audit" if mode in ("gaps","gaps_aggressive") else "目标内容 gate"
        log(f"{label}: CLAP CUDA 批量扫描 {len(items)} 个音频")
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        worker_dir = str(WORKER.parent)
        env["PYTHONPATH"] = worker_dir + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        q = run_hidden(
            _worker_command() + [str(request_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            check=False,
        )
        if q.returncode != 0:
            tail = "\n".join(q.stderr.splitlines()[-12:])
            raise RuntimeError(f"CLAP worker exit={q.returncode}: {tail}")

        try:
            out = json.loads(q.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"CLAP worker returned invalid JSON: {q.stdout[:500]!r}"
            ) from exc

        normalized = {}
        for source in items:
            result = out.get(source)
            if result is None:
                # Resolve/case differences should be rare; fall back to a
                # case-insensitive key match before declaring the file missing.
                lower = source.lower()
                for key, value in out.items():
                    if key.lower() == lower:
                        result = value
                        break
            if not isinstance(result, dict):
                log(f"CLAP {mode}: 单文件结果缺失，跳过: {source}")
                continue
            if result.get("decision") == "ERROR":
                log(
                    f"CLAP {mode}: 单文件失败，跳过: {source}: "
                    f"{result.get('error','unknown')}"
                )
                continue
            normalized[source] = result
        return normalized
    finally:
        try:
            request_path.unlink(missing_ok=True)
        except Exception:
            pass


def evaluate_batch(paths: Iterable[Path], log=print) -> dict[str, dict]:
    return _run_batch(paths, "gate", log)


def evaluate_batch_cached(paths: Iterable[Path], log=print) -> dict[str, dict]:
    """Gate-only batch with an output-file identity cache.

    This is intended for post-clean whole-track validation: unchanged FLACs do
    not reload CLAP, while cache misses are still grouped into one GPU worker.
    """
    paths=[Path(p).resolve() for p in paths]
    out={}; missing=[]; cache_hits=0
    for path in paths:
        cp=_gate_cache_path(path)
        try:
            item=json.loads(cp.read_text(encoding="utf-8"))
            if isinstance(item,dict) and item.get("decision")!="ERROR":
                out[str(path)]=item
                cache_hits+=1
                continue
        except Exception:
            pass
        missing.append(path)
    if cache_hits:
        log(f"净化后目标二审: CLAP 缓存命中 {cache_hits}/{len(paths)}")
    if missing:
        fresh=_run_batch(missing,"gate",log)
        out.update(fresh)
        CACHE_DIR.mkdir(parents=True,exist_ok=True)
        for path in missing:
            item=fresh.get(str(path))
            if not isinstance(item,dict):
                continue
            try:
                _gate_cache_path(path).write_text(
                    json.dumps(item,ensure_ascii=False),encoding="utf-8"
                )
            except Exception:
                pass
    return out


def evaluate_gap_batch(paths: Iterable[Path], log=print, aggressive=False) -> dict[str, dict]:
    return _run_batch(paths, "gaps_aggressive" if aggressive else "gaps", log)


def evaluate_gate_and_gap_batch(paths: Iterable[Path], log=print, aggressive=False):
    """Run file-level gate + dense gap localization in one CLAP worker.

    Unchanged sources reuse a versioned on-disk result cache. Missing sources are
    processed together so the CLAP model is still loaded only once per batch.
    """
    paths=[Path(p).resolve() for p in paths]
    mode="gate_gaps_aggressive" if aggressive else "gate_gaps"
    combined={}
    missing=[]
    cache_hits=0
    for path in paths:
        cp=_combined_cache_path(path,aggressive)
        try:
            item=json.loads(cp.read_text(encoding="utf-8"))
            if isinstance(item,dict) and isinstance(item.get("gate"),dict):
                combined[str(path)]=item
                cache_hits+=1
                continue
        except Exception:
            pass
        missing.append(path)
    if cache_hits:
        log(f"目标内容 gate: CLAP 缓存命中 {cache_hits}/{len(paths)}")
    if missing:
        fresh=_run_batch(missing,mode,log)
        combined.update(fresh)
        CACHE_DIR.mkdir(parents=True,exist_ok=True)
        for path in missing:
            item=fresh.get(str(path))
            if not isinstance(item,dict):
                continue
            try:
                cp=_combined_cache_path(path,aggressive)
                cp.write_text(json.dumps(item,ensure_ascii=False),encoding="utf-8")
            except Exception:
                pass

    gates={};gaps={}
    for source,item in combined.items():
        if not isinstance(item,dict):
            continue
        gate=item.get("gate")
        gap=item.get("gaps")
        if isinstance(gate,dict):
            if gate.get("decision")=="ERROR":
                log(f"CLAP combined: gate 失败，跳过: {source}: {gate.get('error','unknown')}")
            else:
                gates[source]=gate
        if isinstance(gap,dict):
            gaps[source]=gap
    return gates,gaps
