from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def model_root() -> Path:
    env=os.environ.get("ASMR_MODEL_ROOT")
    if env:
        p=Path(env).expanduser()
        if p.is_dir():
            return p.resolve()
    return ROOT / "models"


def _existing(*candidates: Path) -> Path | None:
    for p in candidates:
        p = Path(p)
        if p.exists():
            return p
    return None


def audiosetfit_src() -> Path:
    env = os.environ.get("ASMR_AUDIOSETFIT_SRC")
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates += [
        ROOT / "vendor" / "audiosetfit" / "src",
        ROOT.parent / "third_party" / "audiosetfit" / "src",
    ]
    p = _existing(*candidates)
    if p is None:
        raise FileNotFoundError(
            "AudioSetFit source not found. Set ASMR_AUDIOSETFIT_SRC or place it under "
            "vendor/audiosetfit/src."
        )
    return p



def python_runtime(env_python: str = "ASMR_PYTHON") -> Path:
    py = os.environ.get(env_python)
    candidates=[]
    if py:
        candidates.append(Path(py))
    common=os.environ.get("ASMR_PYTHON")
    if common and env_python!="ASMR_PYTHON":
        candidates.append(Path(common))
    candidates += [
        ROOT / "runtime" / "python.exe",
        ROOT / ".venv" / "Scripts" / "python.exe",
        ROOT.parent / "venv_new" / "Scripts" / "python.exe",
        Path(sys.executable),
    ]
    resolved=_existing(*candidates)
    if resolved is None:
        raise FileNotFoundError(
            f"Python runtime not found. Set {env_python} or ASMR_PYTHON, or create .venv."
        )
    return resolved

def worker_command(worker_script: Path, env_exe: str = "ASMR_WORKER_EXE",
                   env_python: str = "ASMR_WORKER_PYTHON",
                   packaged_exe: str | None = None) -> list[str]:
    worker_script = Path(worker_script).resolve()

    exe = os.environ.get(env_exe)
    if exe and Path(exe).is_file():
        return [str(Path(exe).resolve())]

    if packaged_exe:
        candidate = ROOT / "runtime" / packaged_exe
        if candidate.is_file():
            return [str(candidate)]

    py = os.environ.get(env_python)
    candidates = []
    if py:
        candidates.append(Path(py))
    common = os.environ.get("ASMR_PYTHON")
    if common:
        candidates.append(Path(common))
    candidates += [
        ROOT / "runtime" / "python.exe",
        ROOT / ".venv" / "Scripts" / "python.exe",
        ROOT.parent / "venv_new" / "Scripts" / "python.exe",
        Path(sys.executable),
    ]
    resolved = _existing(*candidates)
    if resolved is None:
        raise FileNotFoundError(
            f"Python runtime for {worker_script.name} not found. Set {env_python} or "
            "ASMR_PYTHON, or create .venv."
        )
    return [str(resolved), str(worker_script)]


def v9_worker_command(worker_script: Path) -> list[str]:
    return worker_command(
        worker_script,
        env_exe="ASMR_V9_WORKER_EXE",
        env_python="ASMR_V9_PYTHON",
        packaged_exe="ASMRV9Worker.exe",
    )



def m2d_repo() -> Path:
    env=os.environ.get("ASMR_M2D_REPO")
    candidates=[]
    if env:
        candidates.append(Path(env))
    candidates += [
        ROOT / "vendor" / "m2d",
        ROOT / "third_party" / "m2d",
    ]
    p=_existing(*candidates)
    if p is None:
        raise FileNotFoundError(
            "M2D source not found. Run setup_windows.ps1 or set ASMR_M2D_REPO."
        )
    return p


def m2d_checkpoint() -> Path:
    env=os.environ.get("ASMR_M2D_CHECKPOINT")
    rel=Path("m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025")/"checkpoint-30.pth"
    candidates=[]
    if env:
        candidates.append(Path(env))
    candidates += [
        model_root() / "m2d_clap_2025" / rel,
        ROOT / "external" / "m2d_clap_2025" / rel,
    ]
    p=_existing(*candidates)
    if p is None:
        raise FileNotFoundError(
            "M2D-CLAP 2025 checkpoint not found. Run setup_windows.ps1 or set "
            "ASMR_M2D_CHECKPOINT."
        )
    return p

def m2d_runtime_checkpoint() -> Path:
    """Prefer the slim, inference-only M2D checkpoint when available.

    The runtime snapshot is a bit-identical ``backbone.state_dict()`` extracted
    from the pinned full checkpoint. Falling back to the full checkpoint keeps
    older installs functional and does not change model outputs.
    """
    env=os.environ.get("ASMR_M2D_RUNTIME_CHECKPOINT")
    candidates=[]
    if env:
        candidates.append(Path(env))
    full=m2d_checkpoint()
    if full.name.endswith(".runtime-backbone.pth"):
        candidates.append(full)
    else:
        candidates.append(full.with_name(full.stem+".runtime-backbone"+full.suffix))
    p=_existing(*candidates)
    return p if p is not None else full


def m2d_torchscript() -> Path | None:
    """Resolve traced runtime even when the full training checkpoint was retired."""
    env=os.environ.get("ASMR_M2D_TORCHSCRIPT")
    candidates=[]
    if env and Path(env).is_file():return Path(env)
    full_env=os.environ.get("ASMR_M2D_CHECKPOINT")
    if full_env:
        sibling=Path(full_env).with_name("checkpoint-30.runtime-m2d.ts")
        return sibling if sibling.is_file() else None
    model_dir="m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025"
    candidates.extend([model_root()/"m2d_clap_2025"/model_dir/"checkpoint-30.runtime-m2d.ts",ROOT/"external"/"m2d_clap_2025"/model_dir/"checkpoint-30.runtime-m2d.ts"])
    p=_existing(*candidates)
    return p if p is not None and p.is_file() else None


def torch_lib_dirs() -> list[Path]:
    dirs=[]
    env=os.environ.get("ASMR_TORCH_LIB")
    if env:
        dirs.append(Path(env))
    runtime_candidates = [
        ROOT / ".venv" / "Lib" / "site-packages" / "torch" / "lib",
        ROOT / "runtime" / "Lib" / "site-packages" / "torch" / "lib",
        ROOT.parent / "venv_new" / "Lib" / "site-packages" / "torch" / "lib",
    ]
    # Honor an explicitly selected ASMR_PYTHON runtime as a complete runtime,
    # including its CUDA DLLs. This matters when the lightweight GUI/main
    # process and the heavy CUDA worker use different Python installations.
    try:
        runtime_py = python_runtime("ASMR_PYTHON")
        runtime_root = (
            runtime_py.parent.parent
            if runtime_py.parent.name.lower() == "scripts"
            else runtime_py.parent
        )
        runtime_candidates.append(
            runtime_root / "Lib" / "site-packages" / "torch" / "lib"
        )
    except Exception:
        pass
    dirs.extend(runtime_candidates)
    try:
        import torch
        dirs.append(Path(torch.__file__).resolve().parent / "lib")
    except Exception:
        pass
    seen=set();out=[]
    for p in dirs:
        key=str(p.resolve()).lower() if p.exists() else str(p).lower()
        if p.exists() and key not in seen:
            seen.add(key);out.append(p)
    return out
