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


ROOT = Path(__file__).resolve().parent
from runtime_paths import model_root, python_runtime, worker_command
GPU_PYTHON = python_runtime("ASMR_VOCAL_PYTHON")
WORKER = Path(__file__).with_name("vocal_prominence_gate_worker.py")


def _worker_command():
    return worker_command(
        WORKER,
        env_exe="ASMR_VOCAL_WORKER_EXE",
        env_python="ASMR_VOCAL_PYTHON",
    )
CACHE_DIR = Path(__file__).with_name(".vocal_prominence_cache")
CACHE_VERSION = "vocal_prominence_sample24_v4_runtime_decoupled"


def _edge_sha256(path: Path, chunk_bytes=1024 * 1024):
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


def model_asset_paths():
    commercial = ROOT / "external" / "vocalburst_x3" / "commercial"
    assets = [
        WORKER,
        ROOT / "runtime_paths.py",
        model_root() / "vocal_burst_detector_v2" / "vocal_burst_mlp_v2.pt",
        model_root() / "voiceclap_commercial" / "config.json",
        model_root() / "voiceclap_commercial" / "model.safetensors",
        ROOT / "voiceclap_audio_only.py",
        ROOT / "dual_vocal_shared_heads.py",
        ROOT / "dual_vocal_gate_worker.py",
        ROOT / "external" / "yamnet" / "yamnet.onnx",
        ROOT / "external" / "yamnet" / "yamnet_class_map.csv",
        *sorted(commercial.glob("vocal_burst_mlp_prod_s*.pt")),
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
        "backend_request": os.environ.get(
            "ASMR_VOCAL_V2_VOICECLAP_BACKEND", "auto"
        ).strip().lower(),
        "shared_dual_request": os.environ.get(
            "ASMR_SHARED_DUAL", "1"
        ).strip().lower(),
        "assets": _asset_stamp(),
    }
    key = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return CACHE_DIR / f"{key}.json"


def _run_batch(paths: Iterable[Path], log=print) -> dict[str, dict]:
    items = [str(Path(p).resolve()) for p in paths]
    if not items:
        return {}
    if not WORKER.exists():
        raise FileNotFoundError(
            f"vocal prominence worker not found: {WORKER}"
        )

    fd, name = tempfile.mkstemp(
        prefix="asmr_vocal_prominence_", suffix=".json"
    )
    os.close(fd)
    request = Path(name)
    try:
        request.write_text(
            json.dumps({"paths": items}, ensure_ascii=False),
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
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
            tail = "\n".join(q.stderr.splitlines()[-12:])
            raise RuntimeError(
                f"vocal prominence worker exit={q.returncode}: {tail}"
            )
        try:
            raw = json.loads(q.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"vocal prominence worker invalid JSON: {q.stdout[:500]!r}"
            ) from exc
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
                log(f"vocal prominence: 单文件结果缺失，跳过: {source}")
                continue
            if result.get("decision") == "ERROR":
                log(
                    "vocal prominence: 单文件失败，跳过: "
                    f"{source}: {result.get('error','unknown')}"
                )
                continue
            out[source] = result
        return out
    finally:
        try:
            request.unlink(missing_ok=True)
        except Exception:
            pass


def evaluate_batch_cached(
    paths: Iterable[Path], log=print
) -> dict[str, dict]:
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
        log(f"人声突出度 gate: 缓存命中 {hits}/{len(paths)}")
    if missing:
        log(f"人声突出度 gate: LAION vocal-burst 扫描 {len(missing)} 个成品")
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
