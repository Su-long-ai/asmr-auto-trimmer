from __future__ import annotations
import hashlib, json, shutil, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from runtime_paths import model_root

def require(ok,msg):
    if not ok:
        raise SystemExit("VERIFY_FAIL: "+msg)

def require_files(folder,names):
    folder=model_root()/folder
    require(folder.is_dir(),f"model dir missing: {folder}")
    for name in names:
        require((folder/name).is_file(),f"model file missing: {folder/name}")

def main():
    require(shutil.which("ffmpeg") is not None,"ffmpeg not on PATH")
    require(shutil.which("ffprobe") is not None,"ffprobe not on PATH")
    from runtime_paths import m2d_repo,m2d_checkpoint,m2d_runtime_checkpoint,m2d_torchscript,audiosetfit_src
    require(m2d_repo().is_dir(),"M2D source missing")
    require(m2d_checkpoint().is_file(),"M2D checkpoint missing")
    require(audiosetfit_src().is_dir(),"AudioSetFit source missing")
    require_files("faster_whisper_base",["config.json","model.bin","tokenizer.json","vocabulary.txt"])
    require_files("faster_whisper_small",["config.json","model.bin","tokenizer.json","vocabulary.txt"])
    require_files("voiceclap_commercial",["config.json","model.safetensors"])
    require_files("vocal_burst_detector_v2",["vocal_burst_mlp_v2.pt"])
    require_files("clap_htsat_unfused",["config.json","pytorch_model.bin","preprocessor_config.json"])
    import sklearn, joblib
    require(sklearn.__version__=="1.9.0",f"unexpected scikit-learn build: {sklearn.__version__}")
    require(joblib.__version__=="1.5.3",f"unexpected joblib build: {joblib.__version__}")
    import torch
    require(torch.__version__=="2.13.0+cu126",f"unexpected torch build: {torch.__version__}")
    require(torch.cuda.is_available(),"Production preference pipeline requires CUDA but torch.cuda.is_available() is false")
    import torchvision
    require(torchvision.__version__=="0.28.0+cu126",f"unexpected torchvision build: {torchvision.__version__}")
    import asmr_post_audit
    require(Path(asmr_post_audit._whisper_ref("base")).is_dir(),"base ASR did not resolve locally")
    require(Path(asmr_post_audit._whisper_ref("small")).is_dir(),"small ASR did not resolve locally")
    import stereo_semantic_gate_v4
    require(Path(stereo_semantic_gate_v4.model_ref()).is_dir(),"V9 CLAP did not resolve locally")
    from voiceclap_audio_only import model_asset_paths
    require(all(Path(p).is_file() for p in model_asset_paths()),"VoiceCLAP did not resolve locally")
    import asmr_batch_trim
    import v9_preference_veto_bridge
    import fresh_preference_ranker_final_v9_conditional
    import v10_preference_policy_bridge
    import v10_preference_policy_worker
    import v11_breath_guard
    import v11_preference_guard_worker
    import v11_preference_guard_bridge
    import v12_stereo_asym_veto
    import v12_preference_stereoasym_dualphase_worker
    import v12_preference_stereoasym_dualphase_bridge
    import v12_temporal_pair_veto_research
    import v13_second_family_dualphase_bridge
    import asmr_v2_shadow
    import v070_boundary_raw1_shadow
    import nextgen_product
    import nextgen_selector
    require((ROOT/"nextgen_runtime_heads_v1.npz").is_file(),"NextGen runtime heads missing")
    require((ROOT/"nextgen_runtime_heads_v1.json").is_file(),"NextGen runtime metadata missing")
    ng=nextgen_selector.get_selector()
    require(ng.meta.get("schema")=="asmr_nextgen_runtime_heads_v1","unexpected NextGen head schema")
    expected_ng={
        "alpha_local":0.15,"alpha_interval":0.85,"beta_contrast60":0.25,
        "bias":0.25,"segment_cost":4.0,"min_keep_s":6.0,
    }
    require(ng.selector==expected_ng,"NextGen runtime selector parameters drifted")
    require((ROOT/"fresh_preference_rescue_v10_machine.joblib").is_file(),"V10 machine rescue model missing")
    require(abs(float(v11_breath_guard.THRESHOLD)-0.21)<1e-12,"unexpected V11 guard threshold")
    require(abs(float(v12_stereo_asym_veto.QFLUX_THRESHOLD)-1.75)<1e-12,"unexpected V12 qflux threshold")
    require(abs(float(v12_stereo_asym_veto.RMS_CV_GAP_THRESHOLD)-0.806281476020813)<1e-12,"unexpected V12 RMS-CV-gap threshold")
    require(abs(float(v13_second_family_dualphase_bridge.F1_THRESHOLD)-0.0022)<1e-12,"unexpected V13 f1 threshold")
    require(abs(float(v13_second_family_dualphase_bridge.F2_THRESHOLD)-(-2.8))<1e-12,"unexpected V13 f2 threshold")
    boundary_asset=ROOT/"v070_boundary_raw1_head_v1.npz"
    require(boundary_asset.is_file(),"v0.7 boundary artifact missing")
    require(hashlib.sha256(boundary_asset.read_bytes()).hexdigest()=="d4fa9eac9d0409a897092846176154d177faee14f66a67358cce1a9abdca9d25","v0.7 boundary artifact hash mismatch")
    require((ROOT/"v070_boundary_raw1_head_v1.json").is_file(),"v0.7 boundary metadata missing")
    require((ROOT/"asmr_v2_shadow.py").is_file(),"v0.7 raw-frame extractor dependency missing")
    manifest=json.loads((ROOT/"release_manifest.json").read_text(encoding="utf-8-sig"))
    runtime_version=(ROOT/"VERSION").read_text(encoding="utf-8-sig").strip()
    require(manifest.get("version")==runtime_version,f"release manifest version mismatch: {manifest.get('version')} != {runtime_version}")
    require(manifest.get("candidate_status") in ("PRODUCTION","RELEASE_CANDIDATE"),"release manifest has invalid candidate status")
    print("VERIFY_OK")
    print("python",sys.executable)
    print("m2d",m2d_repo())
    print("checkpoint",m2d_checkpoint())
    print("runtime_checkpoint",m2d_runtime_checkpoint())
    print("torchscript",m2d_torchscript())
    print("audiosetfit",audiosetfit_src())
    print("whisper_base",asmr_post_audit._whisper_ref("base"))
    print("whisper_small",asmr_post_audit._whisper_ref("small"))
    print("v9_clap",stereo_semantic_gate_v4.model_ref())
    print("v10_rescue_model",ROOT/"fresh_preference_rescue_v10_machine.joblib")
    print("v11_guard_threshold",v11_breath_guard.THRESHOLD)

if __name__=="__main__":
    main()
