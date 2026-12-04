from __future__ import annotations

import atexit
import json
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Iterable


def _hidden_startup_kwargs() -> dict:
    out = {}
    if os.name == "nt":
        out["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0
        out["startupinfo"] = si
    return out


def run_hidden(*args, **kwargs):
    for k, v in _hidden_startup_kwargs().items():
        kwargs.setdefault(k, v)
    return subprocess.run(*args, **kwargs)


from runtime_paths import python_runtime, worker_command
GPU_PYTHON = python_runtime("ASMR_SED_PYTHON")
WORKER = Path(__file__).with_name("asmr_sed_gate_worker.py")


def _worker_command():
    return worker_command(
        WORKER,
        env_exe="ASMR_SED_WORKER_EXE",
        env_python="ASMR_SED_PYTHON",
    )

_SERVER = None
_SERVER_LOCK = threading.RLock()


def _validate_paths() -> None:
    if not WORKER.exists():
        raise FileNotFoundError(f"ASMR SED worker not found: {WORKER}")


def _start_server(log=print):
    global _SERVER
    _validate_paths()
    if _SERVER is not None and _SERVER.poll() is None:
        return _SERVER

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    kwargs = _hidden_startup_kwargs()
    proc = subprocess.Popen(
        _worker_command() + ["--server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
        **kwargs,
    )
    ready_line = proc.stdout.readline() if proc.stdout else ""
    if not ready_line:
        tail = ""
        if proc.poll() is not None and proc.stderr is not None:
            tail = "\n".join(proc.stderr.read().splitlines()[-12:])
        try:
            proc.kill()
        except Exception:
            pass
        raise RuntimeError(f"ASMR SED persistent worker failed to start: {tail}")
    try:
        ready = json.loads(ready_line)
    except json.JSONDecodeError as exc:
        try:
            proc.kill()
        except Exception:
            pass
        raise RuntimeError(
            f"ASMR SED persistent worker invalid ready message: {ready_line[:300]!r}"
        ) from exc
    if not ready.get("ready"):
        try:
            proc.kill()
        except Exception:
            pass
        raise RuntimeError(f"ASMR SED persistent worker not ready: {ready}")
    _SERVER = proc
    log(f"ASMR-SED 常驻 worker 已就绪 ({ready.get('device','unknown')})")
    return proc


def _stop_server_locked(log=None) -> None:
    global _SERVER
    proc = _SERVER
    _SERVER = None
    if proc is None:
        return
    try:
        if proc.poll() is None and proc.stdin is not None:
            proc.stdin.write(json.dumps({"shutdown": True}) + "\n")
            proc.stdin.flush()
            if proc.stdout is not None:
                proc.stdout.readline()
            proc.wait(timeout=5)
    except Exception:
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass
    if log is not None:
        log("ASMR-SED 常驻 worker 已释放")


def shutdown_sed_server(log=None) -> None:
    with _SERVER_LOCK:
        _stop_server_locked(log)


def _request_persistent(items, log=print) -> dict:
    with _SERVER_LOCK:
        proc = _start_server(log)
        try:
            if proc.stdin is None or proc.stdout is None:
                raise RuntimeError("persistent worker stdio unavailable")
            proc.stdin.write(json.dumps({"paths": items}, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                tail = ""
                if proc.poll() is not None and proc.stderr is not None:
                    tail = "\n".join(proc.stderr.read().splitlines()[-12:])
                raise RuntimeError(
                    f"persistent worker exited without response: {tail}"
                )
            out = json.loads(line)
            if "__server_error__" in out:
                raise RuntimeError(out["__server_error__"])
            return out
        except Exception:
            _stop_server_locked()
            raise


def _request_oneshot(items) -> dict:
    _validate_paths()
    fd, request_name = tempfile.mkstemp(prefix="asmr_sed_support_", suffix=".json")
    os.close(fd)
    request_path = Path(request_name)
    try:
        request_path.write_text(
            json.dumps({"paths": items}, ensure_ascii=False), encoding="utf-8"
        )
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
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
            raise RuntimeError(f"ASMR SED worker exit={q.returncode}: {tail}")
        try:
            return json.loads(q.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"ASMR SED worker returned invalid JSON: {q.stdout[:500]!r}"
            ) from exc
    finally:
        try:
            request_path.unlink(missing_ok=True)
        except Exception:
            pass


def _normalize(items, out, log=print) -> dict[str, dict]:
    normalized = {}
    for source in items:
        result = out.get(source)
        if result is None:
            lower = source.lower()
            for key, value in out.items():
                if key.lower() == lower:
                    result = value
                    break
        if not isinstance(result, dict):
            log(f"ASMR-SED: 单文件结果缺失，跳过: {source}")
            continue
        if result.get("decision") == "ERROR":
            log(f"ASMR-SED: 单文件失败，跳过: {source}: {result.get('error','unknown')}")
            continue
        normalized[source] = result
    return normalized


def evaluate_support_batch(paths: Iterable[Path], log=print) -> dict[str, dict]:
    items = [str(Path(p).resolve()) for p in paths]
    if not items:
        return {}
    sed_root = Path(__file__).resolve().parent / "third_party" / "ASMR-Sound-Event-Detection"
    required = (sed_root / "src" / "model.py", sed_root / "last_checkpoint.pth")
    if not all(p.is_file() for p in required):
        log("二级目标确认: ASMR-SED 可选 Advanced 资产未安装，跳过")
        return {}
    log(f"二级目标确认: ASMR-SED 扫描 {len(items)} 个疑难/候选音频")
    try:
        out = _request_persistent(items, log)
    except Exception as exc:
        # Keep the previous one-shot path as a reliability fallback.  A server
        # lifecycle bug must never broaden or weaken the SED decision policy.
        log(f"ASMR-SED 常驻 worker 不可用，回退一次性 worker ({type(exc).__name__}: {exc})")
        out = _request_oneshot(items)
    return _normalize(items, out, log)


atexit.register(shutdown_sed_server)
