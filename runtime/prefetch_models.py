from __future__ import annotations
import argparse
import os
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT=Path(__file__).resolve().parent
MODELS=Path(os.environ.get("ASMR_MODEL_ROOT", ROOT/"models")).expanduser()

CORE=[
    {
        "repo":"laion/clap-htsat-unfused",
        "revision":"8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a",
        "dir":"clap_htsat_unfused",
    },
    {
        "repo":"Systran/faster-whisper-base",
        "revision":"ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
        "dir":"faster_whisper_base",
        "allow":["config.json","model.bin","tokenizer.json","vocabulary.txt"],
    },
    {
        "repo":"Systran/faster-whisper-small",
        "revision":"536b0662742c02347bc0e980a01041f333bce120",
        "dir":"faster_whisper_small",
        "allow":["config.json","model.bin","tokenizer.json","vocabulary.txt"],
    },
    {
        "repo":"laion/voiceclap-commercial",
        "revision":"4e0170bf9a7e29704dd3a26ca92855b3cdd8706c",
        "dir":"voiceclap_commercial",
        "allow":["config.json","model.safetensors"],
    },
    {
        "repo":"laion/vocal-burst-detector-v2",
        "revision":"b34f75be960a5a26a4abb0eef46be164a9ef4ff1",
        "dir":"vocal_burst_detector_v2",
        "allow":["vocal_burst_mlp_v2.pt"],
    },
]

ADVANCED=[
    {
        "repo":"MIT/ast-finetuned-audioset-10-10-0.4593",
        "revision":"main",
        "dir":"ast_finetuned_audioset",
    },
]


def fetch(spec):
    dst=MODELS/spec["dir"]
    dst.mkdir(parents=True,exist_ok=True)
    print(f"[model] {spec['repo']} @ {spec['revision']} -> {dst}",flush=True)
    kwargs={
        "repo_id":spec["repo"],
        "revision":spec["revision"],
        "local_dir":str(dst),
    }
    if spec.get("allow"):
        kwargs["allow_patterns"]=spec["allow"]
    snapshot_download(**kwargs)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--advanced",action="store_true")
    args=ap.parse_args()
    MODELS.mkdir(parents=True,exist_ok=True)
    for spec in CORE:
        fetch(spec)
    if args.advanced:
        for spec in ADVANCED:
            fetch(spec)
    print("MODEL_PREFETCH_OK",flush=True)


if __name__=="__main__":
    main()
