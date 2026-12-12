from pathlib import Path
p=Path(r"D:\ASMR\_CURRENT_ASMR_PROJECT\release\asmr-auto-trimmer-v070-candidate\runtime\runtime_paths.py")
s=p.read_text(encoding="utf-8")

old='''ROOT = Path(__file__).resolve().parent


def model_root() -> Path:
    env=os.environ.get("ASMR_MODEL_ROOT")
    if env:
        p=Path(env).expanduser()
        if p.is_dir():
            return p.resolve()
    return ROOT / "models"
'''
new='''ROOT = Path(__file__).resolve().parent
_REUSE_PROFILE_CACHE=None


def _reuse_profile_values() -> dict[str, str]:
    """Read the launcher reuse profile without mutating process environment."""
    global _REUSE_PROFILE_CACHE
    if _REUSE_PROFILE_CACHE is not None:
        return dict(_REUSE_PROFILE_CACHE)
    out={}
    local=os.environ.get("LOCALAPPDATA")
    if local:
        profile=Path(local)/"ASMR-Auto-Trimmer"/"reuse-profile.env"
        try:
            if profile.is_file():
                for raw in profile.read_text(encoding="utf-8-sig").splitlines():
                    line=raw.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key,val=line.split("=",1)
                    key=key.strip();val=val.strip().strip('"')
                    if key and val:
                        out[key]=val
        except Exception:
            out={}
    _REUSE_PROFILE_CACHE=dict(out)
    return out


def _env_or_profile(name: str) -> str | None:
    env=os.environ.get(name)
    if env and env.strip():
        return env.strip()
    val=_reuse_profile_values().get(name)
    return val.strip() if val and val.strip() else None


def model_root() -> Path:
    env=_env_or_profile("ASMR_MODEL_ROOT")
    if env:
        p=Path(env).expanduser()
        if p.is_dir():
            return p.resolve()
    return ROOT / "models"
'''
if old not in s: raise SystemExit("root/model anchor missing")
s=s.replace(old,new,1)

repls={
'''    env = os.environ.get("ASMR_AUDIOSETFIT_SRC")
''':'''    env = _env_or_profile("ASMR_AUDIOSETFIT_SRC")
''',
'''    py = os.environ.get(env_python)
''':'''    py = _env_or_profile(env_python)
''',
'''    common=os.environ.get("ASMR_PYTHON")
''':'''    common=_env_or_profile("ASMR_PYTHON")
''',
'''    exe = os.environ.get(env_exe)
''':'''    exe = _env_or_profile(env_exe)
''',
'''    py = os.environ.get(env_python)
    candidates = []
''':'''    py = _env_or_profile(env_python)
    candidates = []
''',
'''    common = os.environ.get("ASMR_PYTHON")
''':'''    common = _env_or_profile("ASMR_PYTHON")
''',
'''    env=os.environ.get("ASMR_M2D_REPO")
''':'''    env=_env_or_profile("ASMR_M2D_REPO")
''',
'''    env=os.environ.get("ASMR_M2D_CHECKPOINT")
''':'''    env=_env_or_profile("ASMR_M2D_CHECKPOINT")
''',
'''    env=os.environ.get("ASMR_TORCH_LIB")
''':'''    env=_env_or_profile("ASMR_TORCH_LIB")
'''
}
for old2,new2 in repls.items():
    if old2 in s:
        s=s.replace(old2,new2,1)

p.write_text(s,encoding="utf-8")
print("patched",p)
