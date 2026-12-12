from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

HERE = Path(__file__).resolve().parent
from runtime_paths import model_root, python_runtime, worker_command
GPU_PYTHON = python_runtime("ASMR_SEMANTIC_PYTHON")
WORKER = HERE / "semantic_target_evidence_worker.py"


def _worker_command():
    return worker_command(
        WORKER,
        env_exe="ASMR_SEMANTIC_WORKER_EXE",
        env_python="ASMR_SEMANTIC_PYTHON",
    )
CACHE_DIR = HERE / ".semantic_target_evidence_cache"
CACHE_VERSION = "asmr_semantic_target_evidence_v8_shared_vocal_sample24"


def run_hidden(*args, **kwargs):
    if os.name == "nt":
        kwargs.setdefault("creationflags", getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
        if "startupinfo" not in kwargs:
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 0
            kwargs["startupinfo"] = si
    return subprocess.run(*args, **kwargs)


def _edge_sha256(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha256()
    h.update(str(size).encode("ascii"))
    h.update(b"\0")
    with path.open("rb") as f:
        h.update(f.read(chunk_bytes))
        if size > chunk_bytes:
            f.seek(max(chunk_bytes, size - chunk_bytes))
            h.update(f.read(chunk_bytes))
    return h.hexdigest()


def model_asset_paths() -> list[Path]:
    aoxo = HERE / "external" / "aoxo_asmr_v2"
    assets = [
        aoxo / "model.safetensors",
        aoxo / "config.json",
        aoxo / "preprocessor_config.json",
        aoxo / "tokenizer.json",
        aoxo / "tokenizer_config.json",
        aoxo / "merges.txt",
        aoxo / "vocab.json",
        HERE / "semantic_target_evidence.py",
        HERE / "vocal_prominence_gate_worker.py",
        HERE / "voiceclap_audio_only.py",
        HERE / "asmr_sed_gate_bridge.py",
        HERE / "asmr_sed_gate_worker.py",
        HERE / "runtime_paths.py",
        model_root() / "vocal_burst_detector_v2" / "vocal_burst_mlp_v2.pt",
        model_root() / "voiceclap_commercial" / "config.json",
        model_root() / "voiceclap_commercial" / "model.safetensors",
        HERE / "third_party" / "ASMR-Sound-Event-Detection" / "last_checkpoint.pth",
        WORKER,
    ]
    command = _worker_command()
    runtime = Path(command[0])
    if runtime.is_file():
        assets.append(runtime)
    return [Path(x) for x in assets if Path(x).is_file()]


def _asset_stamp():
    out = []
    for p in model_asset_paths():
        st = p.stat()
        out.append({
            "path": str(p.resolve()).lower(),
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "edge_sha256": _edge_sha256(p),
        })
    return out

def _cache_path(path: Path) -> Path:
    path = Path(path).resolve()
    st = path.stat()
    payload = {
        "v": CACHE_VERSION,
        "source": str(path).lower(),
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "source_edge_sha256": _edge_sha256(path),
        "assets": _asset_stamp(),
    }
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{key}.json"


def _run_batch(paths: Iterable[Path], log=print) -> dict[str, dict]:
    items = [str(Path(p).resolve()) for p in paths]
    if not items:
        return {}
    if not WORKER.is_file():
        raise FileNotFoundError(f"semantic target worker not found: {WORKER}")

    fd, name = tempfile.mkstemp(prefix="asmr_semantic_target_", suffix=".json")
    os.close(fd)
    request = Path(name)
    try:
        request.write_text(json.dumps({"paths": items}, ensure_ascii=False), encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        q = run_hidden(
            _worker_command() + [str(request)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            check=False,
        )
        if q.returncode != 0:
            tail = "\n".join(q.stderr.splitlines()[-20:])
            raise RuntimeError(f"semantic target worker exit={q.returncode}: {tail}")
        try:
            raw = json.loads(q.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"semantic target worker invalid JSON: {q.stdout[:500]!r}") from exc

        out = {}
        for source in items:
            result = raw.get(source)
            if result is None:
                low = source.lower()
                for k, value in raw.items():
                    if k.lower() == low:
                        result = value
                        break
            if not isinstance(result, dict):
                log(f"语义目标证据: 单文件结果缺失，fail-open: {source}")
                continue
            if result.get("decision") == "ERROR":
                log(f"语义目标证据: 单文件失败，fail-open: {source}: {result.get('error','unknown')}")
                continue
            out[source] = result

        # Third independent model is expensive enough that it is only asked to
        # resolve Aoxo+LAION ambiguity.  It has positive-only authority: a high
        # mouth-event score can rescue/confirm target presence; a low score can
        # never create a no-target rejection.
        ambiguous = [
            Path(source) for source, result in out.items()
            if result.get("state") == "AMBIGUOUS"
        ]
        if ambiguous:
            shutdown_sed_server = None
            try:
                from asmr_sed_gate_bridge import evaluate_support_batch, shutdown_sed_server
                from semantic_target_evidence import classify_semantic_target_evidence
                sed_results = evaluate_support_batch(ambiguous, log)
                for path in ambiguous:
                    source = str(path.resolve())
                    result = out.get(source)
                    if not isinstance(result, dict):
                        continue
                    sed = sed_results.get(source)
                    fused = classify_semantic_target_evidence(
                        result.get("aoxo"), result.get("laion"), sed
                    )
                    result["sed"] = sed
                    result["fusion"] = fused
                    result["state"] = fused["state"]
                    result["reason"] = fused["reason"]
            except Exception as sed_exc:
                log(
                    "语义目标证据: ASMR-SED tie-break 不可用，保持双模型结果 "
                    f"({type(sed_exc).__name__}: {sed_exc})"
                )
            finally:
                if shutdown_sed_server is not None:
                    try:
                        shutdown_sed_server()
                    except Exception:
                        pass
        return out
    finally:
        try:
            request.unlink(missing_ok=True)
        except Exception:
            pass


def evaluate_batch_cached(paths: Iterable[Path], log=print) -> dict[str, dict]:
    paths = [Path(p).resolve() for p in paths]
    out = {}
    missing = []
    hits = 0
    for path in paths:
        cp = _cache_path(path)
        try:
            item = json.loads(cp.read_text(encoding="utf-8"))
            if isinstance(item, dict) and item.get("decision") != "ERROR":
                out[str(path)] = item
                hits += 1
                continue
        except Exception:
            pass
        missing.append(path)

    if hits:
        log(f"语义目标证据: 缓存命中 {hits}/{len(paths)}")
    if missing:
        log(f"语义目标证据: ASMR-CLAP + specific licking 扫描 {len(missing)} 个成品")
        fresh = _run_batch(missing, log)
        out.update(fresh)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        for path in missing:
            item = fresh.get(str(path))
            if not isinstance(item, dict):
                continue
            try:
                _cache_path(path).write_text(
                    json.dumps(item, ensure_ascii=False),
                    encoding="utf-8",
                )
            except Exception:
                pass
    return out
