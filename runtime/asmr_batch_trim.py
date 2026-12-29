from __future__ import annotations
import argparse, csv, hashlib, json, math, os, shutil, subprocess, sys, tempfile, threading, time, traceback
from pathlib import Path
from typing import Iterable
from datetime import datetime, timezone
import numpy as np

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

SUPPORTED={".wav",".flac",".mp3",".m4a",".aac",".ogg",".opus",".wma"}
STANDARD_RESULT_CACHE_SCHEMA="standard_v18_result_cache_v060_residual_guard_v1"
POST_CLEAN_TARGET_GATE_ENGINE="clap_postclean_strict_earlick_v7"
POST_CLEAN_TARGET_POLICY_ENGINE="product_quality_precision_first_v1"
POLICY_ONLY_REPLAY_COMPATIBLE = {
    ("standard_v9_result_cache_v8_extreme_quiet_core",
     "ebc233f7c64e96ef42916272e6972da82ffaf6a6287c1cd453ad41ea00847ea4"),
    ("standard_v10_result_cache_v9_product_quality_first",
     "d81b915f549c2e4ff88e7b55a9f7273740b57c0d20a5ed5a0f23bf8e18e02bec"),
}
VOCAL_PROMINENCE_GATE_ENGINE="laion_voiceclap_vocalburst_plus_x3c_yamnet_boundary_v3_perf_v4"
STANDARD_INTERMEDIATE_FLAC_ENABLED=os.environ.get(
    "ASMR_STANDARD_INTERMEDIATE_FLAC","1"
).strip().lower() not in ("0","false","off","no")
INTERMEDIATE_FLAC_COMPRESSION=max(
    0,min(12,int(os.environ.get("ASMR_INTERMEDIATE_FLAC_COMPRESSION","5")))
)
_PIPELINE_FINGERPRINT_CACHE=None


def _edge_sha256(path:Path,chunk_bytes=1024*1024):
    """Cheap content identity: hash file size plus first/last 1 MiB."""
    path=Path(path)
    size=path.stat().st_size
    h=hashlib.sha256()
    h.update(str(size).encode("ascii")); h.update(b"\0")
    with path.open("rb") as f:
        h.update(f.read(chunk_bytes))
        if size>chunk_bytes:
            f.seek(max(chunk_bytes,size-chunk_bytes))
            h.update(f.read(chunk_bytes))
    return h.hexdigest()


def _standard_pipeline_fingerprint():
    """Fingerprint decision-bearing local code so semantic edits invalidate reuse."""
    global _PIPELINE_FINGERPRINT_CACHE
    if _PIPELINE_FINGERPRINT_CACHE is not None:
        return _PIPELINE_FINGERPRINT_CACHE
    here=Path(__file__).resolve().parent
    names=("asmr_batch_trim.py","asmr_post_audit.py",
           "asmr_sed_gate_bridge.py","asmr_sed_gate_worker.py",
           "clap_target_gate_bridge.py","clap_target_gate_worker.py",
           "vocal_prominence_gate_bridge.py","vocal_prominence_gate_worker.py",
           "dual_vocal_gate_bridge.py","dual_vocal_gate_worker.py",
           "voiceclap_audio_only.py",
           "semantic_target_evidence.py",
           "semantic_target_evidence_bridge.py",
           "semantic_target_evidence_worker.py",
           "absolute_quiet_shadow.py",
           "product_quality_short_island.py",
           "product_quality_candidate_gate.py",
           "product_quality_terminal_tail.py",
           "product_quality_quiet_island.py",
           "runtime_paths.py",
           "v12_preference_stereoasym_dualphase_bridge.py","v12_preference_stereoasym_dualphase_worker.py","v12_stereo_asym_veto.py","v13_second_family_dualphase_bridge.py","v12_temporal_pair_veto_research.py","v11_preference_guard_bridge.py","v11_preference_guard_worker.py","v11_breath_guard.py","v10_preference_policy_worker.py",
           "fresh_preference_rescue_v10_machine.joblib",
           "v9_preference_veto_bridge.py","v9_preference_veto_worker.py",
           "fresh_preference_ranker_final_v9_conditional.py",
           "fresh_preference_ranker_final_v8_composite.py",
           "fresh_preference_ranker_final_v7.joblib",
           "stereo_semantic_gate_v4.py",
           "stereo_pair_preference_head_v4_textonly.joblib",
           "clap_reference_bank.npz")
    h=hashlib.sha256()
    for name in names:
        p=here/name
        h.update(name.encode("utf-8")); h.update(b"\0")
        h.update(p.read_bytes()); h.update(b"\0")

    # Decision-bearing model assets must participate in completed-result
    # identity too.  Code-only fingerprints can otherwise reuse stale reports
    # after a cached HF/ONNX/head checkpoint is replaced.  Use cheap edge
    # content identity + size/mtime rather than hashing hundreds of MiB in full.
    try:
        from voiceclap_audio_only import model_asset_paths
        from vocal_prominence_gate_bridge import (
            model_asset_paths as vocal_v2_model_asset_paths,
        )
        from semantic_target_evidence_bridge import (
            model_asset_paths as semantic_model_asset_paths,
        )
        commercial=here/"external"/"vocalburst_x3"/"commercial"
        model_assets=[
            here/"external"/"yamnet"/"yamnet.onnx",
            here/"external"/"yamnet"/"yamnet_class_map.csv",
            *model_asset_paths(),
            *vocal_v2_model_asset_paths(),
            *semantic_model_asset_paths(),
            *sorted(commercial.glob("vocal_burst_mlp_prod_s*.pt")),
        ]
    except Exception as exc:
        model_assets=[]
        h.update(f"dual_model_asset_resolution_error:{type(exc).__name__}:{exc}".encode("utf-8"))
        h.update(b"\0")
    for p in model_assets:
        p=Path(p)
        h.update(str(p.resolve()).lower().encode("utf-8")); h.update(b"\0")
        try:
            st=p.stat()
            h.update(str(int(st.st_size)).encode("ascii")); h.update(b":")
            h.update(str(int(st.st_mtime_ns)).encode("ascii")); h.update(b":")
            h.update(_edge_sha256(p).encode("ascii"))
        except Exception as exc:
            h.update(f"missing:{type(exc).__name__}:{exc}".encode("utf-8"))
        h.update(b"\0")
    _PIPELINE_FINGERPRINT_CACHE=h.hexdigest()
    return _PIPELINE_FINGERPRINT_CACHE


def _standard_resume_identity(src:Path):
    src=Path(src).resolve(); st=src.stat()
    return {
        "schema":STANDARD_RESULT_CACHE_SCHEMA,
        "source_path":str(src),
        "source_size":int(st.st_size),
        "source_mtime_ns":int(st.st_mtime_ns),
        "source_edge_sha256":_edge_sha256(src),
        "pipeline_sha256":_standard_pipeline_fingerprint(),
    }


def _post_clean_target_reject_reason(gate:dict|None):
    """Return a conservative whole-track reject reason, or None to keep.

    The raw CLAP accepted flag is deliberately *not* authoritative here.  The
    post-clean gate only rejects narrow high-confidence shapes observed in
    human hard negatives: speech-dominant/no-reference remnants, a strong
    hard-negative match without any specific/strong-positive counter-evidence,
    or an all-window breathing/moaning-dominant remainder with virtually zero
    target evidence. Ambiguous CLAP rejects otherwise fail open.
    """
    if not isinstance(gate,dict) or gate.get("decision")=="ERROR":
        return None
    if bool(gate.get("accepted",False)):
        return None
    ref05=int(gate.get("reference_hits_ge_0_05",0) or 0)
    specific05=int(gate.get("specific_hits_ge_0_05",0) or 0)
    strong=int(gate.get("strong_positive_hits",0) or 0)
    speech=float(gate.get("speech_mean",0.0) or 0.0)
    target_mean=float(gate.get("mean_score",0.0) or 0.0)
    target_median=float(gate.get("median_score",0.0) or 0.0)
    hardneg=float(gate.get("hard_negative_margin_median",0.0) or 0.0)
    target_max=float(gate.get("max_score",0.0) or 0.0)

    if (ref05==0 and specific05==0 and strong==0
            and speech>=0.50 and target_mean<=0.20 and target_median<=0.10):
        return "speech_dominant_no_reference_target"
    if specific05==0 and strong==0 and hardneg<=-0.15:
        return "hard_negative_without_specific_target"

    # Human-reviewed no-value remainder: raw CLAP already rejects, there is no
    # reference/specific/strong-positive counterevidence anywhere, and several
    # moderate negative signals agree without any one of the older hard vetoes
    # being extreme enough.  Keep this branch deliberately narrow so ambiguous
    # texture-rich rejects still fail open.
    if (ref05==0 and specific05==0 and strong==0
            and target_mean<=0.18 and target_median<=0.16 and target_max<0.50
            and speech>=0.30 and hardneg<=0.0):
        return "no_positive_evidence_moderate_negative_consensus"

    # A short cleaned remainder can be almost entirely breath/moan with no
    # substantive target texture.  Do not reject merely because a few windows
    # contain breathing: require *every* scored window to be strongly breath-
    # dominated and virtually no target/reference evidence anywhere.
    windows=list(gate.get("windows") or [])
    breath=[
        float((w.get("scores") or {}).get("breathing and moaning",0.0) or 0.0)
        for w in windows
    ]
    if breath:
        sb=sorted(breath)
        n=len(sb)
        breath_median=(sb[n//2] if n%2 else (sb[n//2-1]+sb[n//2])/2.0)
        breath_min=sb[0]
    else:
        breath_median=0.0
        breath_min=0.0
    if (ref05==0 and specific05==0 and strong==0
            and len(breath)>=4
            and target_mean<=0.03 and target_max<=0.05
            and breath_median>=0.55 and breath_min>=0.35):
        return "breathing_moaning_dominant_no_reference_target"
    return None


def _semantic_vocal_gate_reuse(semantic:dict|None):
    """Return exact semantic-worker sample24 vocal evidence when safe to reuse.

    The semantic worker now uses the exact same full-track 16 kHz decode,
    linspace-24 sampling, VoiceCLAP audio-only weights and vocal-burst head as
    the final vocal gate.  Reuse only when no independent dual-vocal
    confirmation is required; boundary cases keep the original worker path.
    """
    if not isinstance(semantic,dict):
        return None
    laion=semantic.get("laion")
    if not isinstance(laion,dict):
        return None
    reuse=laion.get("vocal_gate_reuse")
    if not isinstance(reuse,dict):
        return None
    marker=reuse.get("semantic_sample24_reuse") or {}
    if marker.get("status")!="EXACT_SHARED_AUDIO_ONLY":
        return None
    n=int(reuse.get("sample_count",0) or 0)
    ratio=float(reuse.get("strong_vocal_ratio",0.0) or 0.0)
    vocal_median=float(reuse.get("vocal_median",0.0) or 0.0)
    mouth_median=float(reuse.get("mouth_median",0.0) or 0.0)
    old_reject=bool(
        n>=20 and ratio>=0.90
        and vocal_median>=0.95 and mouth_median<=0.04
    )
    if n>=20 and ratio>=0.60 and not old_reject:
        return None
    return dict(reuse)


def _needs_dual_vocal_confirmation(gate:dict|None):
    """Escalate only broad old-gate positives to the expensive independent check."""
    if not isinstance(gate,dict) or gate.get("decision")=="ERROR":
        return False
    n=int(gate.get("sample_count",0) or 0)
    ratio=float(gate.get("strong_vocal_ratio",0.0) or 0.0)
    return n>=20 and ratio>=0.60


def _dual_vocal_boundary_plan(gate:dict|None):
    if not isinstance(gate,dict):
        return {}
    dense=gate.get("boundary_dense") or {}
    plan=dense.get("plan") or {}
    return plan if isinstance(plan,dict) else {}


def _dual_vocal_needs_salvage(gate:dict|None):
    return _dual_vocal_boundary_plan(gate).get("action")=="SALVAGE"


def _dual_vocal_boundary_pending(gate:dict|None):
    return _dual_vocal_boundary_plan(gate).get("action")=="KEEP_REVIEW_BOUNDARY"


def _dual_vocal_reject_reason(gate:dict|None):
    """Human-calibrated x3c + YAMNet whole-track / boundary consensus."""
    if not isinstance(gate,dict) or gate.get("decision")=="ERROR":
        return None
    plan=_dual_vocal_boundary_plan(gate)
    if plan.get("action")=="REJECT_FRAGMENTED":
        return "dual_dense_boundary_fragmentation_human_calibrated"
    if plan.get("action")=="REJECT_AFTER_SALVAGE_NO_TARGET":
        return "dual_boundary_salvage_no_target_content"
    n=int(gate.get("sample_count",0) or 0)
    xcount=int(gate.get("x3c_risky_count",0) or 0)
    jcount=int(gate.get("joint_bad_count",0) or 0)
    if n>=24 and xcount>=12 and jcount>=12:
        return "dual_x3c_yamnet_human_calibrated_consensus"
    return None


def _vocal_prominence_reject_reason(gate:dict|None):
    """Final whole-track human-vocal veto; never an interval-cut authority."""
    if not isinstance(gate,dict) or gate.get("decision")=="ERROR":
        return None
    dual_reason=_dual_vocal_reject_reason(gate.get("dual_confirmation"))
    if dual_reason:
        return dual_reason
    n=int(gate.get("sample_count",0) or 0)
    ratio=float(gate.get("strong_vocal_ratio",0.0) or 0.0)
    vocal_median=float(gate.get("vocal_median",0.0) or 0.0)
    mouth_median=float(gate.get("mouth_median",0.0) or 0.0)
    if (n>=20 and ratio>=0.90
            and vocal_median>=0.95 and mouth_median<=0.04):
        return "loud_vocal_dominant_sample_consensus"
    return None


def _resume_source_identity_matches(old:dict|None, expected:dict) -> bool:
    if not isinstance(old,dict):
        return False
    keys=("source_path","source_size","source_mtime_ns","source_edge_sha256")
    return all(old.get(k)==expected.get(k) for k in keys)


def _try_policy_only_replay(rd:dict, src:Path, expected:dict, log=print):
    """Replay only the final product policy for one explicitly compatible pipeline.

    This is intentionally narrow.  It never reuses across unknown pipeline
    changes and never recomputes model evidence.  Source identity must match
    exactly; the old report must be a completed OK product with the same raw
    target detector and vocal gate evidence.
    """
    old_id=rd.get("resume_identity") or {}
    compat=(old_id.get("schema"),old_id.get("pipeline_sha256"))
    if compat not in POLICY_ONLY_REPLAY_COMPATIBLE:
        return False
    if not _resume_source_identity_matches(old_id,expected):
        return False
    if rd.get("status")!="OK":
        return False

    post=rd.get("post_clean_target_gate") or {}
    vocal=rd.get("vocal_prominence_gate") or {}
    if post.get("engine")!="clap_postclean_strict_earlick_v7":
        return False
    if vocal.get("engine")!=VOCAL_PROMINENCE_GATE_ENGINE:
        return False
    if vocal.get("policy_decision")!="KEEP":
        return False
    if not isinstance(post.get("semantic_target_evidence"),dict):
        return False
    if post.get("decision") not in {"ACCEPT_TARGET_CONTENT","REJECT_NO_TARGET_CONTENT"}:
        return False

    from semantic_target_evidence import apply_to_old_clap_reject
    old_reason=_post_clean_target_reject_reason(post)
    new_reason,semantic_policy=apply_to_old_clap_reject(
        old_reason,post,post.get("semantic_target_evidence")
    )

    post=dict(post)
    post["engine"]=POST_CLEAN_TARGET_GATE_ENGINE
    post["policy_engine"]=POST_CLEAN_TARGET_POLICY_ENGINE
    post["semantic_target_policy"]=semantic_policy
    if new_reason:
        post["policy_decision"]="REJECT_NO_TARGET_CONTENT"
        post["policy_reason"]=new_reason
        rd["status"]="REJECT_NO_TARGET_CONTENT"
    else:
        post["policy_decision"]="KEEP"
        if semantic_policy=="semantic_target_rescue":
            post["policy_reason"]="semantic_target_rescue"
        elif post.get("accepted",False):
            post["policy_reason"]="accepted_by_clap"
        else:
            post["policy_reason"]="semantic_ambiguous_keep_existing_policy"
        rd["status"]="OK"

    if rd["status"]=="OK":
        try:
            quality_shadow=_product_quality_target_anchor_shadow_for_path(
                Path(rd.get("output","")),post
            )
        except Exception as quality_exc:
            quality_shadow={
                "engine":"product_quality_target_anchor_v2_global_median_guard",
                "authority":"TARGET_ANCHORED_SHORT_ISLAND_SHADOW",
                "status":"ERROR",
                "error":f"{type(quality_exc).__name__}: {quality_exc}",
                "candidate_count":0,"reject_count":0,
                "candidates":[],"reject_intervals":[],
            }
        post["product_quality_target_anchor_shadow"]=quality_shadow
        alignment=_product_quality_timeline_alignment(
            Path(rd.get("output","")),target=post,vocal=vocal
        )
        vocal=dict(vocal)
        vocal["product_quality_timeline_alignment"]=alignment
        if not alignment.get("aligned",False):
            terminal_tail_shadow=_stale_local_quality_shadow(
                "product_quality_terminal_vocal_tail_shadow_v1",
                "SHADOW_ONLY_NO_DESTRUCTIVE_AUTHORITY",
                alignment,
                decision="SKIP_STALE_TIMELINE",proposal=None,
            )
            quiet_island_shadow=_stale_local_quality_shadow(
                "product_quality_quiet_island_shadow_v1",
                "SHADOW_ONLY_NO_DESTRUCTIVE_AUTHORITY",
                alignment,
                decision="SKIP_STALE_TIMELINE",
                proposal_count=0,proposals=[],
            )
        else:
            try:
                from product_quality_terminal_tail import (
                    evaluate_terminal_tail_shadow,
                )
                terminal_tail_shadow=evaluate_terminal_tail_shadow(post,vocal)
            except Exception as tail_exc:
                terminal_tail_shadow={
                    "engine":"product_quality_terminal_vocal_tail_shadow_v1",
                    "authority":"SHADOW_ONLY_NO_DESTRUCTIVE_AUTHORITY",
                    "decision":"ERROR",
                    "proposal":None,
                    "error":f"{type(tail_exc).__name__}: {tail_exc}",
                }
            try:
                from product_quality_quiet_island import (
                    evaluate_quiet_island_shadow,
                )
                final_analysis=(
                    (rd.get("final_cleanup") or {}).get("final_analysis") or {}
                )
                quiet_island_shadow=evaluate_quiet_island_shadow(
                    final_analysis,post,vocal
                )
            except Exception as quiet_exc:
                quiet_island_shadow={
                    "engine":"product_quality_quiet_island_shadow_v1",
                    "authority":"SHADOW_ONLY_NO_DESTRUCTIVE_AUTHORITY",
                    "decision":"ERROR",
                    "proposal_count":0,
                    "proposals":[],
                    "error":f"{type(quiet_exc).__name__}: {quiet_exc}",
                }
        vocal["product_quality_terminal_tail_shadow"]=terminal_tail_shadow
        vocal["product_quality_quiet_island_shadow"]=quiet_island_shadow
        rd["vocal_prominence_gate"]=vocal

    rd["post_clean_target_gate"]=post
    rd["resume_identity"]=expected
    rd["policy_only_replay"]={
        "from_schema":old_id.get("schema"),
        "from_pipeline_sha256":old_id.get("pipeline_sha256"),
        "policy_engine":POST_CLEAN_TARGET_POLICY_ENGINE,
        "reason":"model_evidence_unchanged_source_identity_exact",
    }
    log(
        f"仅重放最终产品策略: {src.name} "
        f"[{rd['status']}]（复用已有 ASR/CLAP/SED/vocal 证据）"
    )
    return True


def _try_reuse_completed_standard(src:Path,out_dir:Path,artifact_base:str,log=print):
    """Reuse an identical result, or do a narrowly approved policy-only replay."""
    src=Path(src).resolve(); out_dir=Path(out_dir)
    rp=out_dir/f"{artifact_base}_report.json"
    summary=out_dir/"batch_summary.csv"
    if not rp.exists() or not summary.exists():
        return None
    try:
        rd=json.loads(rp.read_text(encoding="utf-8"))
        expected=_standard_resume_identity(src)
        replayed=False
        if rd.get("resume_identity")!=expected:
            replayed=_try_policy_only_replay(rd,src,expected,log)
            if not replayed:
                return None
            rp.write_text(json.dumps(rd,ensure_ascii=False,indent=2),encoding="utf-8")

        status=str(rd.get("status","") or "")
        if status not in {"OK","REJECT_DENSE_SPEECH","REJECT_QUIET_OR_DISCONTINUOUS","REJECT_NO_TARGET_CONTENT","REJECT_VOCAL_PROMINENCE"}:
            return None
        gate=(rd.get("target_content_gate") or {}).get("engine","")
        if gate!="standard_content_agnostic_auditok_v9":
            return None
        post_gate=rd.get("post_clean_target_gate") or {}
        vocal_gate=rd.get("vocal_prominence_gate") or {}
        if status=="OK":
            if post_gate.get("policy_decision")!="KEEP":
                return None
            if post_gate.get("policy_engine") not in {None,POST_CLEAN_TARGET_POLICY_ENGINE}:
                return None
            if vocal_gate.get("policy_decision")!="KEEP":
                return None
            if vocal_gate.get("engine")!=VOCAL_PROMINENCE_GATE_ENGINE:
                return None
            if _needs_dual_vocal_confirmation(vocal_gate):
                dual=vocal_gate.get("dual_confirmation") or {}
                if dual.get("policy_decision")!="KEEP":
                    return None
            out=Path(rd.get("output","") or "")
            if not out.is_file() or out.stat().st_size<=0:
                return None
        else:
            if (status=="REJECT_NO_TARGET_CONTENT"
                    and post_gate.get("policy_decision")!="REJECT_NO_TARGET_CONTENT"):
                return None
            if status=="REJECT_VOCAL_PROMINENCE":
                if vocal_gate.get("policy_decision")!="REJECT_VOCAL_PROMINENCE":
                    return None
                if vocal_gate.get("engine")!=VOCAL_PROMINENCE_GATE_ENGINE:
                    return None
            # Policy-only replay intentionally keeps the old candidate audio as
            # cache/blind evidence; report status prevents publication.
            canonical=(out_dir/f"{artifact_base}_trimmed.flac")
            if canonical.exists() and not rd.get("policy_only_replay"):
                return None

        with summary.open("r",newline="",encoding="utf-8-sig") as f:
            for old_row in csv.DictReader(f):
                try:
                    same=Path(old_row.get("source","")).resolve()==src
                except Exception:
                    same=False
                if not same or old_row.get("target_gate_engine")!=gate:
                    continue
                row=dict(old_row)
                if replayed:
                    row["status"]=status
                    row["post_clean_target_engine"]=POST_CLEAN_TARGET_GATE_ENGINE
                    row["post_clean_target_policy_engine"]=POST_CLEAN_TARGET_POLICY_ENGINE
                    row["post_clean_target_policy_decision"]=post_gate.get("policy_decision","")
                    row["post_clean_target_policy_reason"]=post_gate.get("policy_reason","")
                    row["policy_only_replay"]="1"
                    row["output"]=rd.get("output","") or row.get("output","")
                elif row.get("status")!=status:
                    continue
                log(f"复用已完成标准结果: {src.name} [{status}]")
                return row
    except Exception as e:
        log(f"标准结果复用检查失败，正常重跑: {src.name} ({type(e).__name__}: {e})")
    return None

SR_ANALYSIS=16000
VAD_THRESHOLD=0.50
MIN_SPEECH_MS=250
MIN_SILENCE_MS=150
SPEECH_PAD_MS=100

# User's preferred policy
GROUP_GAP=2.5
LONG_SINGLE=5.0
DENSE_SPAN=9.0
DENSE_SPEECH=5.5
DENSE_RATIO=0.48

# Short but speech-dense blocks (robust to a missed tiny VAD segment).
SHORT_DENSE_GAP=3.0
SHORT_DENSE_MIN_SPAN=6.0
SHORT_DENSE_MAX_SPAN=14.0
SHORT_DENSE_MIN_SPEECH=5.0
SHORT_DENSE_MIN_RATIO=0.60

# Intermittent long speech: many short utterances across one conversational stretch.
INTERMITTENT_GAP=6.0
INTERMITTENT_MIN_SPAN=14.0
INTERMITTENT_MIN_SPEECH=9.0
INTERMITTENT_MIN_RATIO=0.40
INTERMITTENT_LEADIN_LOOKBACK=15.0
INTERMITTENT_QUIET_RUN=1.5

# Long low-activity / near-silent stretches.
LOW_ACTIVITY_WINDOW=10.0
LOW_ACTIVITY_MIN_REGION=30.0
LOW_ACTIVITY_MAX_SPEECH_PER_WINDOW=0.5
LOW_ACTIVITY_MAX_ACTIVE_FRAC=0.55
LOW_ACTIVITY_BRIDGE_MAX_ACTIVE_FRAC=0.65

# Aggressive-mode quiet pruning. These are intentionally much shorter than the
# standard 30s low-activity rule, but still long enough to avoid a choppy edit
# rhythm around ordinary breaths and tiny pauses.
AGGR_QUIET_WINDOW=4.0
AGGR_QUIET_MIN_REGION=8.0
AGGR_QUIET_MAX_SPEECH_PER_WINDOW=0.25
AGGR_QUIET_MAX_ACTIVE_FRAC=0.30
AGGR_QUIET_BRIDGE_MAX_ACTIVE_FRAC=0.45
AGGR_QUIET_EDGE_MIN=6.0

# Standard-mode quiet pruning is content-agnostic: if a span is sustained
# low-RMS, remove it regardless of whether it is licking/oil/mouth/etc.
STD_LOW_VOLUME_RATIO=0.12
STD_LOW_VOLUME_BRIDGE_RATIO=0.18
STD_LOW_VOLUME_MIN_REGION=5.0
STD_LOW_VOLUME_EDGE_MIN=3.0
STD_LOW_VOLUME_ROBUST_WINDOW=6.0
STD_LOW_VOLUME_ROBUST_MIN_QUIET=4.0
STD_LOW_VOLUME_ROBUST_MIN_FRAC=0.70
STD_LOW_VOLUME_ROBUST_TRANSIENT_PAD=1.0
STD_LOW_VOLUME_BOUNDARY_SEARCH=1.0
# Final candidate-level perceptual-quiet gate. Relative q90 finds proposals,
# but a proposal is destructive only if its *overall* loudness is also near
# the track's quiet floor. This prevents soft but continuous ASMR from being
# mistaken for silence merely because the rest of the track is much louder.
STD_LOW_VOLUME_MEDIAN_DBFS_FLOOR=-56.5
STD_LOW_VOLUME_MEDIAN_DBFS_CEIL=-52.5
STD_LOW_VOLUME_TRACK_Q10_MARGIN_DB=2.0

# Standard local continuity: independent of sound category.
STD_CONTINUITY_WINDOW=15.0
STD_CONTINUITY_STEP=2.5
STD_CONTINUITY_LOW_RATIO=0.12
STD_CONTINUITY_MAX_LOW_FRAC=0.45
STD_CONTINUITY_MAX_LOW_RUN=1.50
STD_CONTINUITY_MIN_BAD_WINDOWS=2
STD_CONTINUITY_BOUNDARY_SEARCH=1.25
# Do not let natural-boundary search consume too much adjacent continuous
# material outside a verified discontinuity candidate. Search may inspect
# farther away, but the destructive cut itself stays close to the candidate.
STD_CONTINUITY_BOUNDARY_OUTSIDE_PAD=0.35

# V9 preference veto was prospectively validated on complete 12 s stereo
# blocks. Boundary search may snap to a nearby quiet point, but destructive
# authority must stay close to the validated block itself.
V9_PREF_BOUNDARY_SEARCH=0.75
V9_PREF_BOUNDARY_OUTSIDE_PAD=0.35
# v0.7 candidate-only refined residual boundaries are already localized by the
# frozen raw-frame head. Natural-boundary search may inspect a tiny neighborhood
# but may not undo the shrink by expanding back into adjacent KEEP.
V070_PREF_BOUNDARY_SEARCH=0.35
V070_PREF_BOUNDARY_OUTSIDE_PAD=0.10

# External Auditok confirmation for standard-mode discontinuity candidates.
# The local RMS detector remains a cheap proposer; Auditok only runs on those
# candidate slices from the already-decoded 16 kHz mono audio.
AUDITOK_DISCONTINUITY_VALIDATOR="p20"
AUDITOK_DISCONTINUITY_MAX_SILENCE=2.0
AUDITOK_DISCONTINUITY_MIN_DUR=0.15
AUDITOK_DISCONTINUITY_ANALYSIS_WINDOW=0.05
AUDITOK_DISCONTINUITY_MIN_EVENTS=2
AUDITOK_DISCONTINUITY_CONTEXT=2.5

# Human-reviewed boundary refiner.  The p20/2.0s pass above remains the
# conservative gate.  Only after that gate fires do we use a stricter Auditok
# split to recover stable continuous islands inside/around the broad RMS block.
AUDITOK_BOUNDARY_VALIDATOR="p42"
AUDITOK_BOUNDARY_MAX_SILENCE=1.0
AUDITOK_BOUNDARY_PRE_CONTEXT=5.0
AUDITOK_BOUNDARY_POST_CONTEXT=8.0
AUDITOK_BOUNDARY_FRAME_S=0.25
AUDITOK_BOUNDARY_INTERIOR_MIN_DUR=6.0
AUDITOK_BOUNDARY_INTERIOR_MEDIAN_MARGIN_DB=-6.0
AUDITOK_BOUNDARY_INTERIOR_STRONG_FRAC=0.60
AUDITOK_BOUNDARY_INTERIOR_MAX_LOW_FRAC=0.20
AUDITOK_BOUNDARY_INTERIOR_MAX_LOW_RUN_S=1.25
AUDITOK_BOUNDARY_TERMINAL_MIN_DUR=3.0
AUDITOK_BOUNDARY_TERMINAL_MEDIAN_MARGIN_DB=-9.0
AUDITOK_BOUNDARY_TERMINAL_STRONG_FRAC=0.40
AUDITOK_BOUNDARY_TERMINAL_MAX_LOW_FRAC=0.36
AUDITOK_BOUNDARY_TERMINAL_MAX_LOW_RUN_S=1.0
AUDITOK_BOUNDARY_EDGE_SNAP_S=0.75
AUDITOK_BOUNDARY_TERMINAL_SLOP_S=0.55

CLAP_TARGET_WINDOW_S=10.0

LOW_GAP=8.0
LOW_MIN_SPAN=8.0
LOW_MIN_SPEECH=3.5
LOW_QUIET_FRAC=0.85

TAIL_LOOKBACK=60.0
TAIL_MIN_SPEECH=5.0
TAIL_MAX_SPAN=30.0
TAIL_MIN_QUIET_FRAC=0.50

SEARCH=5.5
STEP=0.05
WIN=0.34
XFADE=0.65
MIN_ISLAND=2.0
MIN_KEEP=0.45
FINAL_FLAC_COMPRESSION=5

# Secondary rescue is intentionally one-way: ASMR-SED can recover a CLAP
# hard-negative false reject, but it never vetoes a CLAP accept.  Require the
# older CLAP reference evidence to already be substantial before paying the
# extra model cost.
SED_RESCUE_REF_HITS_005=4
SED_RESCUE_REF_HITS_010=2
# ASMR-SED Mouth_Sounds includes sucking/licking/other mouth actions, so it
# cannot by itself prove *ear licking*.  Rescue also needs repeated direct
# ear-licking CLAP evidence on reference-compatible, non-speech windows.
SED_RESCUE_DIRECT_EAR_MIN=0.15
SED_RESCUE_DIRECT_REF_MIN=0.10
SED_RESCUE_DIRECT_SPEECH_MAX=0.25
SED_RESCUE_DIRECT_HITS=2
SHORT_GAP_SED_MOUTH_FRAC_MAX=0.05
SHORT_GAP_SED_MOUTH_TOP3_MAX=0.10

def run(cmd):
    return run_hidden(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

def probe(path: Path):
    q=run(["ffprobe","-v","error","-select_streams","a:0",
           "-show_entries","stream=sample_rate,channels","-show_entries","format=duration",
           "-of","json",str(path)])
    d=json.loads(q.stdout)
    st=d["streams"][0]
    return float(d["format"]["duration"]), int(st["sample_rate"]), int(st["channels"])

PRODUCT_QUALITY_TIMELINE_TOLERANCE_S=1.0

def _product_quality_timeline_alignment(path:Path,**evidence):
    """Verify local-quality evidence uses the same output timeline as audio."""
    path=Path(path)
    if not path.is_file():
        return {
            "aligned":False,
            "status":"UNAVAILABLE",
            "reason":"audio_path_missing",
            "audio_path":str(path),
            "actual_duration":None,
            "evidence_durations":{},
        }
    try:
        actual=float(probe(path)[0])
    except Exception as exc:
        return {
            "aligned":False,
            "status":"ERROR",
            "reason":"audio_duration_probe_failed",
            "error":f"{type(exc).__name__}: {exc}",
            "audio_path":str(path),
            "actual_duration":None,
            "evidence_durations":{},
        }
    durations={}
    stale=[]
    for name,gate in evidence.items():
        if not isinstance(gate,dict):
            continue
        raw=gate.get("duration")
        if raw in (None,""):
            continue
        try:
            dur=float(raw)
        except (TypeError,ValueError):
            continue
        if dur<=0:
            continue
        durations[name]=dur
        if abs(dur-actual)>PRODUCT_QUALITY_TIMELINE_TOLERANCE_S:
            stale.append(name)
    aligned=not stale
    return {
        "aligned":aligned,
        "status":"ALIGNED" if aligned else "STALE_TIMELINE",
        "reason":"duration_identity_match" if aligned else "evidence_duration_mismatch",
        "audio_path":str(path),
        "actual_duration":actual,
        "evidence_durations":durations,
        "stale_evidence":stale,
        "tolerance_seconds":PRODUCT_QUALITY_TIMELINE_TOLERANCE_S,
    }

def _stale_local_quality_shadow(engine:str,authority:str,alignment:dict,**extra):
    out={
        "engine":engine,
        "authority":authority,
        "status":"SKIP_STALE_TIMELINE",
        "reason":"evidence_timeline_not_aligned_to_audio",
        "timeline_alignment":alignment,
    }
    out.update(extra)
    return out

def decode_analysis(path: Path):
    q=run(["ffmpeg","-v","error","-i",str(path),"-ac","1","-ar",str(SR_ANALYSIS),"-f","f32le","pipe:1"])
    return np.frombuffer(q.stdout,dtype=np.float32).copy()

def decode_analysis_filtergraph(path: Path, filter_lines, final_label: str = "out"):
    """Render a composed edit graph straight to a mono analysis buffer.

    This keeps FFmpeg's real trim/acrossfade/resample semantics while avoiding
    any intermediate WAV/FLAC on disk.  It is intentionally separate from the
    default destructive pipeline until long-track decision parity is proven.
    """
    lines=[str(x).strip() for x in filter_lines if str(x).strip()]
    if not lines:
        return decode_analysis(path)
    fd,tmp=tempfile.mkstemp(prefix="asmr_virtual_",suffix=".filter.txt")
    os.close(fd)
    fp=Path(tmp)
    try:
        fp.write_text(";\n".join(lines),encoding="utf-8")
        q=run([
            "ffmpeg","-v","error","-i",str(path),
            "-filter_complex_script",str(fp),
            "-map",f"[{str(final_label).strip('[]')}]",
            # s32le intentionally matches the integer sample-format path used
            # by the 24-bit FLAC intermediates.  Direct f32le makes FFmpeg use
            # a different stereo->mono normalization (sqrt(2) gain on the
            # real stereo fixture), which perturbs RMS/VAD/ASR thresholds.
            "-ac","1","-ar",str(SR_ANALYSIS),"-f","s32le","pipe:1"
        ])
        pcm=np.frombuffer(q.stdout,dtype="<i4")
        return (pcm.astype(np.float32)/(2.0**31)).copy()
    finally:
        fp.unlink(missing_ok=True)

def decode_analysis_segment(path: Path,start_s:float,end_s:float):
    """Decode only one bounded analysis window; avoids whole-track shadow replay."""
    start_s=max(0.0,float(start_s)); end_s=max(start_s,float(end_s))
    if end_s<=start_s:
        return np.empty(0,dtype=np.float32)
    q=run([
        "ffmpeg","-v","error","-ss",f"{start_s:.6f}",
        "-t",f"{end_s-start_s:.6f}","-i",str(path),
        "-ac","1","-ar",str(SR_ANALYSIS),"-f","f32le","pipe:1"
    ])
    return np.frombuffer(q.stdout,dtype=np.float32).copy()

def _product_quality_target_anchor_shadow_for_path(path:Path,target_gate:dict):
    """Attach candidate-first local quality evidence without edit authority."""
    from product_quality_candidate_gate import (
        evaluate_target_anchor_quality_from_loader,
    )
    path=Path(path)
    alignment=_product_quality_timeline_alignment(path,target=target_gate)
    if not alignment.get("aligned",False):
        return _stale_local_quality_shadow(
            "product_quality_target_anchor_v2_global_median_guard",
            "TARGET_ANCHORED_SHORT_ISLAND_SHADOW",
            alignment,
            candidate_count=0,reject_count=0,
            candidates=[],reject_intervals=[],
        )
    out=evaluate_target_anchor_quality_from_loader(
        target_gate,
        lambda a,b: decode_analysis_segment(path,a,b),
        SR_ANALYSIS,
    )
    out["timeline_alignment"]=alignment
    return out

def finalize_lossless_flac(path: Path, log=print):
    """Compress the fully-audited PCM working file to lossless FLAC."""
    path=Path(path)
    if path.suffix.lower()==".flac":
        return path,{"codec":"flac","compression_level":FINAL_FLAC_COMPRESSION,
                     "source_bytes":path.stat().st_size,"output_bytes":path.stat().st_size,
                     "ratio":1.0}
    out=path.with_suffix(".flac")
    tmp=path.with_name(path.stem+".finalize.tmp.flac")
    source_bytes=path.stat().st_size
    run_hidden([
        "ffmpeg","-y","-v","error","-i",str(path),
        "-map","0:a:0","-map_metadata","0",
        "-c:a","flac","-compression_level",str(FINAL_FLAC_COMPRESSION),
        str(tmp)
    ],check=True)
    output_bytes=tmp.stat().st_size
    tmp.replace(out)
    path.unlink()
    ratio=output_bytes/max(1,source_bytes)
    log(f"最终无损压缩: {path.name} -> {out.name}  "
        f"{source_bytes/1024**2:.1f} MiB -> {output_bytes/1024**2:.1f} MiB "
        f"({ratio*100:.1f}%)")
    return out,{"codec":"flac","compression_level":FINAL_FLAC_COMPRESSION,
                "source_bytes":source_bytes,"output_bytes":output_bytes,
                "ratio":ratio}

def make_unicode_safe_log(log):
    """Prevent console codepage failures from aborting audio processing.

    GUI/file loggers keep the original Unicode text. Only when the logger itself
    raises UnicodeEncodeError do we retry with an ASCII backslash-escaped form.
    """
    if getattr(log,"_asmr_unicode_safe",False):
        return log
    def safe(message):
        try:
            return log(message)
        except UnicodeEncodeError:
            text=str(message).encode("ascii","backslashreplace").decode("ascii")
            return log(text)
    safe._asmr_unicode_safe=True
    return safe


def merge_summary_rows(existing_rows, new_rows):
    """Update batch-summary rows by source without erasing unprocessed files."""
    out=[]
    positions={}
    def key(row):
        src=str(row.get("source","") or "")
        if not src:
            return None
        return os.path.normcase(os.path.abspath(src))
    for row in existing_rows or []:
        row=dict(row)
        k=key(row)
        if k is None:
            out.append(row)
            continue
        if k in positions:
            out[positions[k]]=row
        else:
            positions[k]=len(out)
            out.append(row)
    for row in new_rows or []:
        row=dict(row)
        k=key(row)
        if k is not None and k in positions:
            out[positions[k]]=row
        else:
            if k is not None:
                positions[k]=len(out)
            out.append(row)
    return out


def merge_regions(items, gap=0.25):
    if not items: return []
    items=sorted(items,key=lambda x:x["start"])
    out=[]
    for x in items:
        if not out or x["start"]>out[-1]["end"]+gap:
            out.append({"start":float(x["start"]),"end":float(x["end"]),"reasons":[x]})
        else:
            out[-1]["end"]=max(out[-1]["end"],float(x["end"]))
            out[-1]["reasons"].append(x)
    return out

def filter_standard_low_volume_candidates_by_loudness(times, rms, rows):
    """Veto relative-low candidates that are not perceptually quiet overall.

    The candidate median limit adapts to the track's lower loudness tail but is
    clamped to a conservative dBFS range. This keeps brief transients inside an
    otherwise quiet region from rescuing it, while preventing globally quieter
    ASMR textures from being deleted just because track q90 is high.
    """
    if not rows:
        return []
    t=np.asarray(times,dtype=float)
    v=np.asarray(rms,dtype=float)
    if len(t)==0 or len(t)!=len(v):
        return list(rows)
    db=20.0*np.log10(np.maximum(v,1e-12))
    track_q10_db=float(np.quantile(db,0.10))
    limit_db=float(np.clip(
        track_q10_db+STD_LOW_VOLUME_TRACK_Q10_MARGIN_DB,
        STD_LOW_VOLUME_MEDIAN_DBFS_FLOOR,
        STD_LOW_VOLUME_MEDIAN_DBFS_CEIL,
    ))
    out=[]
    for row in rows:
        a=float(row["start"]); b=float(row["end"])
        mask=(t>=a)&(t<b)
        if not np.any(mask):
            continue
        med_db=float(np.median(db[mask]))
        z=dict(row)
        z["candidate_median_dbfs"]=med_db
        z["quiet_median_limit_dbfs"]=limit_db
        z["track_q10_dbfs"]=track_q10_db
        z["loudness_gate"]="pass" if med_db<=limit_db else "veto_not_quiet"
        if med_db<=limit_db:
            out.append(z)
    return out


def find_standard_low_volume_regions(times, rms, dur, q90, protected_target_windows=None):
    """Find sustained perceptual quiet outside confirmed continuous target runs.

    Strong target windows are expanded one CLAP window backward because the
    semantic anchor is coarse; this protects the human-labelled onset of a
    continuous oil/licking region without protecting unrelated quiet gaps.
    """
    times=[float(x) for x in times]
    vals=[float(x) for x in rms]
    if not times or not vals or len(times)!=len(vals) or q90<=0:
        return []

    raw_protected=[]
    for item in protected_target_windows or []:
        try:
            if isinstance(item,dict):
                a=float(item.get("start",0.0))
                b=float(item.get("end",a+CLAP_TARGET_WINDOW_S))
            else:
                a=float(item[0]); b=float(item[1])
            a=max(0.0,a)
            b=min(float(dur),max(a,b))
            if b>a:
                raw_protected.append((a,b))
        except Exception:
            continue
    raw_protected.sort()

    # Only a repeated/consecutive target run gets one-window onset lookback.
    # An isolated CLAP hit protects itself but cannot shield preceding silence.
    runs=[]
    cur=[]
    for a,b in raw_protected:
        if not cur or a<=cur[-1][0]+CLAP_TARGET_WINDOW_S+1.0:
            cur.append((a,b))
        else:
            runs.append(cur); cur=[(a,b)]
    if cur:
        runs.append(cur)

    protected=[]
    for run in runs:
        a=run[0][0]
        b=max(x[1] for x in run)
        if len(run)>=2:
            a=max(0.0,a-CLAP_TARGET_WINDOW_S)
        protected.append((a,b))

    merged_protected=[]
    for a,b in protected:
        if not merged_protected or a>merged_protected[-1][1]+1e-6:
            merged_protected.append([a,b])
        else:
            merged_protected[-1][1]=max(merged_protected[-1][1],b)
    protected=[(float(a),float(b)) for a,b in merged_protected]
    has_target_map=bool(protected)
    ratio=STD_LOW_VOLUME_RATIO
    bridge_ratio=STD_LOW_VOLUME_BRIDGE_RATIO
    min_region=STD_LOW_VOLUME_MIN_REGION
    thr=max(1e-8,float(q90)*ratio)
    bridge_thr=max(thr,float(q90)*bridge_ratio)

    frame_s=float(np.median(np.diff(times))) if len(times)>1 else 0.5
    frame_s=max(0.05,frame_s)
    half=frame_s/2.0
    protected_mask=[any(a<=t<b for a,b in protected) for t in times]

    out=[]; i=0
    while i<len(vals):
        if protected_mask[i] or vals[i]>thr:
            i+=1
            continue
        j=i; low_count=0; bridge_count=0
        while j<len(vals):
            if protected_mask[j]:
                break
            if vals[j]<=thr:
                low_count+=1; j+=1; continue
            if (vals[j]<=bridge_thr and bridge_count<1 and
                j+1<len(vals) and not protected_mask[j+1] and vals[j+1]<=thr):
                bridge_count+=1; j+=1; continue
            break
        a=max(0.0,times[i]-half)
        b=min(float(dur),times[j-1]+half)
        edge=(a<=1e-6 or b>=float(dur)-half-1e-6)
        need=STD_LOW_VOLUME_EDGE_MIN if edge else min_region
        low_seconds=low_count*frame_s
        if b-a>=need and low_seconds>=max(2.5,need-frame_s):
            out.append({
                "start":a,"end":b,"type":"low_volume_non_target",
                "span":b-a,"low_seconds":low_seconds,
                "threshold_rms":thr,"reference_q90_rms":float(q90),
                "threshold_ratio":ratio,"bridge_frames":bridge_count,
                "detection":"strict_contiguous",
                "target_protection_available":has_target_map,
                "protected_target_windows":len(protected),
            })
        i=max(j,i+1)

    # Perceptual-quiet supplement: a short click/breath/transient should not
    # split an otherwise quiet 6 s region into a 4.5 s core that misses the
    # strict 5 s threshold.  Require the majority of the window to be truly
    # low-RMS and keep the median below the same threshold.
    robust=[]
    win_frames=max(2,int(round(STD_LOW_VOLUME_ROBUST_WINDOW/frame_s)))
    min_low_frames=max(1,int(math.ceil(STD_LOW_VOLUME_ROBUST_MIN_QUIET/frame_s-1e-9)))
    for i in range(0,max(0,len(vals)-win_frames+1)):
        j=i+win_frames
        if any(protected_mask[i:j]):
            continue
        w=np.asarray(vals[i:j],dtype=float)
        low_mask=w<=thr
        low_count=int(np.sum(low_mask))
        low_frac=low_count/max(1,len(w))
        if (low_count<min_low_frames or
            low_frac<STD_LOW_VOLUME_ROBUST_MIN_FRAC or
            float(np.median(w))>thr):
            continue
        low_ids=np.flatnonzero(low_mask)
        if len(low_ids)==0:
            continue
        core_i=i+int(low_ids[0])
        core_j=i+int(low_ids[-1])
        a=max(0.0,times[core_i]-half-STD_LOW_VOLUME_ROBUST_TRANSIENT_PAD)
        b=min(float(dur),times[core_j]+half+STD_LOW_VOLUME_ROBUST_TRANSIENT_PAD)
        if b-a<STD_LOW_VOLUME_EDGE_MIN:
            continue
        robust.append({
            "start":a,"end":b,"type":"low_volume_non_target",
            "span":b-a,"low_seconds":low_count*frame_s,
            "threshold_rms":thr,"reference_q90_rms":float(q90),
            "threshold_ratio":ratio,"bridge_frames":0,
            "detection":"robust_majority_quiet",
            "quiet_fraction":low_frac,
            "target_protection_available":has_target_map,
            "protected_target_windows":len(protected),
        })

    # Merge overlapping strict/robust candidates so reporting does not double
    # count the same perceptually quiet region.
    all_rows=sorted(out+robust,key=lambda x:(x["start"],x["end"]))
    merged=[]
    for row in all_rows:
        if not merged or row["start"]>merged[-1]["end"]+frame_s:
            row=dict(row)
            row["detection_methods"]=[row.get("detection","unknown")]
            merged.append(row)
            continue
        cur=merged[-1]
        cur["end"]=max(float(cur["end"]),float(row["end"]))
        cur["start"]=min(float(cur["start"]),float(row["start"]))
        cur["span"]=cur["end"]-cur["start"]
        cur["low_seconds"]=max(float(cur.get("low_seconds",0.0)),float(row.get("low_seconds",0.0)))
        meth=row.get("detection","unknown")
        if meth not in cur["detection_methods"]:
            cur["detection_methods"].append(meth)
        if "quiet_fraction" in row:
            cur["quiet_fraction"]=max(float(cur.get("quiet_fraction",0.0)),float(row["quiet_fraction"]))
    return filter_standard_low_volume_candidates_by_loudness(times, vals, merged)


def find_standard_discontinuous_regions(times, rms, dur):
    """Find locally sparse/discontinuous activity without classifying sound type."""
    times=[float(x) for x in times]
    vals=np.asarray([float(x) for x in rms],dtype=float)
    if len(times)<4 or len(times)!=len(vals):
        return []
    frame_s=float(np.median(np.diff(times))) if len(times)>1 else 0.5
    frame_s=max(0.05,frame_s)
    half=frame_s/2.0
    win_frames=max(4,int(round(STD_CONTINUITY_WINDOW/frame_s)))
    step_frames=max(1,int(round(STD_CONTINUITY_STEP/frame_s)))
    if len(vals)<win_frames:
        return []

    bad=[]
    for i in range(0,len(vals)-win_frames+1,step_frames):
        w=vals[i:i+win_frames]
        q90=float(np.quantile(w,0.90))
        if q90<=1e-8:
            continue
        low=w <= max(1e-9,q90*STD_CONTINUITY_LOW_RATIO)
        low_frac=float(np.mean(low))
        longest=cur=0
        for flag in low:
            cur=cur+1 if bool(flag) else 0
            longest=max(longest,cur)
        longest_s=float(longest*frame_s)
        if (low_frac>STD_CONTINUITY_MAX_LOW_FRAC or
            longest_s>STD_CONTINUITY_MAX_LOW_RUN):
            bad.append({
                "start":max(0.0,times[i]-half),
                "end":min(float(dur),times[i+win_frames-1]+half),
                "low_fraction":low_frac,
                "longest_low_run_s":longest_s,
                "local_q90_rms":q90,
            })
    if not bad:
        return []

    groups=[]; cur=[bad[0]]
    max_gap=STD_CONTINUITY_STEP+frame_s
    for row in bad[1:]:
        if row["start"]-cur[-1]["start"] <= max_gap+1e-6:
            cur.append(row)
        else:
            groups.append(cur); cur=[row]
    groups.append(cur)

    out=[]
    for g in groups:
        if len(g)<STD_CONTINUITY_MIN_BAD_WINDOWS:
            continue
        # Windows diagnose context; cut only through the final bad-window
        # transition so a newly continuous target segment is not punished by
        # the preceding 15 s lookback.
        a=float(g[0]["start"])
        last_start=float(g[-1]["start"])
        max_start=max(0.0,float(dur)-STD_CONTINUITY_WINDOW)
        if last_start >= max_start-1e-6:
            b=float(dur)
        else:
            b=min(float(dur),last_start+STD_CONTINUITY_STEP-frame_s)
        if a<=STD_CONTINUITY_STEP+1e-6:
            a=0.0
        out.append({
            "start":a,"end":b,"type":"discontinuous_activity",
            "span":b-a,"bad_windows":len(g),
            "max_low_fraction":max(x["low_fraction"] for x in g),
            "max_longest_low_run_s":max(x["longest_low_run_s"] for x in g),
            "window_s":STD_CONTINUITY_WINDOW,
            "step_s":STD_CONTINUITY_STEP,
        })
    return out


def confirm_standard_discontinuous_regions_auditok(audio, regions):
    """Confirm RMS-proposed discontinuity with external Auditok segmentation.

    A proposal is destructive only when Auditok adaptive p20 energy
    segmentation also splits the local candidate into at least two activity
    events. If Auditok is unavailable or errors, retain the old proposal as a
    compatibility fallback.
    """
    if not regions:
        return []
    try:
        import auditok
    except Exception as e:
        out=[]
        for row in regions:
            z=dict(row)
            z["auditok_status"]="unavailable_fallback"
            z["auditok_error"]=f"{type(e).__name__}: {e}"
            out.append(z)
        return out

    confirmed=[]
    for row in regions:
        a=max(0.0,float(row["start"]))
        b=max(a,float(row["end"]))
        verify_a=max(0.0,a-AUDITOK_DISCONTINUITY_CONTEXT)
        verify_b=min(len(audio)/SR_ANALYSIS,b+AUDITOK_DISCONTINUITY_CONTEXT)
        clip=np.asarray(
            audio[int(verify_a*SR_ANALYSIS):int(verify_b*SR_ANALYSIS)],
            dtype=np.float32
        )
        total=len(clip)/SR_ANALYSIS
        if total < max(1.0,AUDITOK_DISCONTINUITY_MIN_DUR):
            continue
        try:
            pcm=(np.clip(clip,-1.0,1.0)*32767.0).astype("<i2").tobytes()
            regs=list(auditok.split(
                pcm,
                sampling_rate=SR_ANALYSIS,
                sample_width=2,
                channels=1,
                min_dur=AUDITOK_DISCONTINUITY_MIN_DUR,
                max_dur=None,
                max_silence=AUDITOK_DISCONTINUITY_MAX_SILENCE,
                max_leading_silence=0,
                max_trailing_silence=0,
                analysis_window=AUDITOK_DISCONTINUITY_ANALYSIS_WINDOW,
                validator=AUDITOK_DISCONTINUITY_VALIDATOR,
            ))
            events=[(float(r.start),float(r.end)) for r in regs]
            active=sum(max(0.0,y-x) for x,y in events)
            gaps=[]
            prev=0.0
            for x,y in events:
                if x>prev:
                    gaps.append(x-prev)
                prev=max(prev,y)
            if total>prev:
                gaps.append(total-prev)
            if len(events) < AUDITOK_DISCONTINUITY_MIN_EVENTS:
                continue
            z=dict(row)
            z["auditok_status"]="confirmed"
            z["auditok_validator"]=AUDITOK_DISCONTINUITY_VALIDATOR
            z["auditok_max_silence_s"]=AUDITOK_DISCONTINUITY_MAX_SILENCE
            z["auditok_event_count"]=len(events)
            z["auditok_context_s"]=AUDITOK_DISCONTINUITY_CONTEXT
            z["auditok_verify_start"]=verify_a
            z["auditok_verify_end"]=verify_b
            z["auditok_events_local"]=[{"start":x,"end":y} for x,y in events]
            z["auditok_longest_gap_s"]=max(gaps,default=0.0)
            z["auditok_active_fraction"]=active/max(total,1e-9)
            confirmed.append(z)
        except Exception as e:
            z=dict(row)
            z["auditok_status"]="error_fallback"
            z["auditok_error"]=f"{type(e).__name__}: {e}"
            confirmed.append(z)
    return confirmed



def _standard_stable_activity_event_keep(*, span, median_margin_db, strong_frac,
                                         low_frac, low_run_s, terminal=False):
    """Return whether one strict Auditok event is worth preserving.

    Interior islands must be long and very stable.  A short island is allowed
    only when it reaches the right edge of the inspected context; this captures
    a real continuous segment that has just begun without rescuing short
    intermittent bursts in the middle of a bad block.
    """
    if terminal:
        return bool(
            float(span)>=AUDITOK_BOUNDARY_TERMINAL_MIN_DUR
            and float(median_margin_db)>=AUDITOK_BOUNDARY_TERMINAL_MEDIAN_MARGIN_DB
            and float(strong_frac)>=AUDITOK_BOUNDARY_TERMINAL_STRONG_FRAC
            and float(low_frac)<=AUDITOK_BOUNDARY_TERMINAL_MAX_LOW_FRAC
            and float(low_run_s)<=AUDITOK_BOUNDARY_TERMINAL_MAX_LOW_RUN_S
        )
    return bool(
        float(span)>=AUDITOK_BOUNDARY_INTERIOR_MIN_DUR
        and float(median_margin_db)>=AUDITOK_BOUNDARY_INTERIOR_MEDIAN_MARGIN_DB
        and float(strong_frac)>=AUDITOK_BOUNDARY_INTERIOR_STRONG_FRAC
        and float(low_frac)<=AUDITOK_BOUNDARY_INTERIOR_MAX_LOW_FRAC
        and float(low_run_s)<=AUDITOK_BOUNDARY_INTERIOR_MAX_LOW_RUN_S
    )


def refine_standard_discontinuous_regions_auditok(audio, regions):
    """Split confirmed discontinuity blocks around stable high-quality islands.

    The existing p20/2.0s Auditok pass is the destructive gate.  This function
    is only a boundary refiner.  It inspects a little context on both sides with
    p42/1.0s, preserves stable continuous events, and returns the complement as
    destructive discontinuity regions.  On any Auditok error it falls back to
    the original confirmed regions rather than broadening deletion.
    """
    if not regions:
        return []
    try:
        import auditok
    except Exception:
        return [dict(r) for r in regions]

    dur=len(audio)/SR_ANALYSIS
    # Merge overlapping expanded contexts so one stable island cannot be
    # protected by one proposal but accidentally deleted by a neighboring one.
    blocks=[]
    for row in sorted(regions,key=lambda z:float(z["start"])):
        a=max(0.0,float(row["start"])-AUDITOK_BOUNDARY_PRE_CONTEXT)
        b=min(float(dur),float(row["end"])+AUDITOK_BOUNDARY_POST_CONTEXT)
        if not blocks or a>blocks[-1]["end"]+0.25:
            blocks.append({"start":a,"end":b,"rows":[row]})
        else:
            blocks[-1]["end"]=max(blocks[-1]["end"],b)
            blocks[-1]["rows"].append(row)

    out=[]
    for block in blocks:
        a=float(block["start"]); b=float(block["end"])
        clip=np.asarray(
            audio[int(a*SR_ANALYSIS):int(b*SR_ANALYSIS)],dtype=np.float32
        )
        total=len(clip)/SR_ANALYSIS
        if total<=0.25:
            continue
        try:
            pcm=(np.clip(clip,-1.0,1.0)*32767.0).astype("<i2").tobytes()
            regs2=list(auditok.split(
                pcm,
                sampling_rate=SR_ANALYSIS,
                sample_width=2,
                channels=1,
                min_dur=AUDITOK_DISCONTINUITY_MIN_DUR,
                max_dur=None,
                max_silence=AUDITOK_BOUNDARY_MAX_SILENCE,
                max_leading_silence=0,
                max_trailing_silence=0,
                analysis_window=AUDITOK_DISCONTINUITY_ANALYSIS_WINDOW,
                validator=AUDITOK_BOUNDARY_VALIDATOR,
            ))

            hop=max(1,int(round(AUDITOK_BOUNDARY_FRAME_S*SR_ANALYSIS)))
            frames=[]
            for i in range(0,len(clip)-hop+1,hop):
                z=clip[i:i+hop]
                rr=float(np.sqrt(np.mean(z*z)+1e-12))
                frames.append((i/SR_ANALYSIS,(i+hop)/SR_ANALYSIS,
                               20.0*np.log10(max(rr,1e-8))))
            if not frames:
                raise RuntimeError("no boundary-refiner frames")
            context_q90=float(np.quantile([x[2] for x in frames],0.90))

            keeps=[];event_meta=[]
            for ev in regs2:
                x=float(ev.start); y=float(ev.end)
                vals=[db for fa,fb,db in frames if fa<y and fb>x]
                if not vals:
                    continue
                arr=np.asarray(vals,dtype=float)
                med=float(np.median(arr))
                strong=float(np.mean(arr>=context_q90-8.0))
                low=float(np.mean(arr<context_q90-12.0))
                cur=mx=0
                for v in arr:
                    cur=cur+1 if v<context_q90-12.0 else 0
                    mx=max(mx,cur)
                low_run=float(mx*AUDITOK_BOUNDARY_FRAME_S)
                span=max(0.0,y-x)
                terminal=bool(y>=total-AUDITOK_BOUNDARY_TERMINAL_SLOP_S)
                keep=_standard_stable_activity_event_keep(
                    span=span,
                    median_margin_db=med-context_q90,
                    strong_frac=strong,
                    low_frac=low,
                    low_run_s=low_run,
                    terminal=terminal,
                )
                xx=0.0 if keep and x<=AUDITOK_BOUNDARY_EDGE_SNAP_S else x
                yy=total if keep and terminal else y
                meta={
                    "start":a+x,"end":a+y,"span":span,
                    "median_margin_db":med-context_q90,
                    "strong_fraction":strong,"low_fraction":low,
                    "longest_low_run_s":low_run,
                    "terminal":terminal,"keep":bool(keep),
                }
                event_meta.append(meta)
                if keep:
                    keeps.append([a+xx,a+yy])

            # Merge keep islands, then return their complement inside context.
            keeps.sort()
            merged_keeps=[]
            for x,y in keeps:
                if not merged_keeps or x>merged_keeps[-1][1]+0.10:
                    merged_keeps.append([x,y])
                else:
                    merged_keeps[-1][1]=max(merged_keeps[-1][1],y)

            cur=a
            cuts=[]
            for x,y in merged_keeps:
                if x-cur>=0.25:
                    cuts.append([cur,x])
                cur=max(cur,y)
            if b-cur>=0.25:
                cuts.append([cur,b])

            for x,y in cuts:
                out.append({
                    "start":x,"end":y,"type":"discontinuous_activity",
                    "span":y-x,
                    "boundary_refined":True,
                    "boundary_validator":AUDITOK_BOUNDARY_VALIDATOR,
                    "boundary_max_silence_s":AUDITOK_BOUNDARY_MAX_SILENCE,
                    "boundary_context_start":a,
                    "boundary_context_end":b,
                    "stable_keep_islands":[{"start":x0,"end":y0}
                                           for x0,y0 in merged_keeps],
                    "boundary_events":event_meta,
                    "refined_from":[{"start":float(r["start"]),"end":float(r["end"])}
                                    for r in block["rows"]],
                })
        except Exception as e:
            # Safety fallback: keep the old destructive extent. Never expand a
            # cut when the stricter boundary refiner itself fails.
            for row in block["rows"]:
                z=dict(row)
                z["boundary_refined"]=False
                z["boundary_refine_error"]=f"{type(e).__name__}: {e}"
                out.append(z)
    out.sort(key=lambda z:float(z["start"]))
    return out


def feature_builder(audio):
    cache={}
    def feat(t):
        k=round(float(t),4)
        if k in cache:return cache[k]
        h=int(WIN*SR_ANALYSIS/2); c=int(float(t)*SR_ANALYSIS)
        lo=max(0,c-h); hi=min(len(audio),c+h)
        y=audio[lo:hi]
        if len(y)<64:return None
        rms=float(np.sqrt(np.mean(y*y)+1e-12))
        n=8192
        yy=np.zeros(n,np.float32)
        yy[:len(y)]=y*np.hanning(len(y)).astype(np.float32)
        lg=np.log(np.abs(np.fft.rfft(yy))+1e-8)
        f=np.array([z.mean() for z in np.array_split(lg,96)],dtype=np.float32)
        f=(f-f.mean())/(f.std()+1e-6)
        cache[k]=(rms,f)
        return cache[k]
    return feat

FINAL_STANDARD_CLEANUP_MAX_PASSES=3
FINAL_STANDARD_CLEANUP_LONG_MIN_S=1200.0
FINAL_STANDARD_CLEANUP_LONG_PROXY_MAX_PASSES=6
FINAL_STANDARD_CLEANUP_LONG_PROXY_ENABLED=os.environ.get(
    "ASMR_LONG_CLEANUP_PROXY","1"
).strip().lower() not in ("0","false","off","no")
FINAL_STANDARD_CLEANUP_LONG_SINGLE_PASS_ENABLED=os.environ.get(
    "ASMR_LONG_CLEANUP_SINGLE_PASS","0"
).strip().lower() not in ("0","false","off","no")


def _analyze_final_standard_cleanup_audio(audio):
    """Run final quiet/discontinuity authorities on one 16 kHz mono buffer."""
    audio=np.asarray(audio,dtype=np.float32)
    dur=len(audio)/SR_ANALYSIS
    hop=int(.5*SR_ANALYSIS)
    times=[]; rms=[]
    for i in range(0,len(audio)-hop+1,hop):
        y=audio[i:i+hop]
        times.append((i+hop/2)/SR_ANALYSIS)
        rms.append(float(np.sqrt(np.mean(y*y)+1e-12)))
    q90=float(np.quantile(rms,.90)) if rms else 1e-6
    low=find_standard_low_volume_regions(times,rms,dur,q90,None)
    from absolute_quiet_shadow import analyze_from_rms as analyze_absolute_quiet_shadow
    absolute_quiet_shadow=analyze_absolute_quiet_shadow(times,rms,dur)
    proposals=find_standard_discontinuous_regions(times,rms,dur)
    confirmed=confirm_standard_discontinuous_regions_auditok(audio,proposals)
    discontinuous=refine_standard_discontinuous_regions_auditok(audio,confirmed)
    return {
        "engine":"final_quiet_auditok_discontinuity_v3",
        "duration":float(dur),
        "low_volume_candidates":low,
        "absolute_quiet_shadow":absolute_quiet_shadow,
        "discontinuous_activity_proposals":proposals,
        "discontinuous_activity_confirmed":confirmed,
        "discontinuous_activity_candidates":discontinuous,
    }


def analyze_final_standard_cleanup(path: Path):
    """Re-run only quiet/discontinuity authorities on the post-speech timeline."""
    path=Path(path)
    return _analyze_final_standard_cleanup_audio(decode_analysis(path))


def _final_standard_cleanup_cuts(analysis):
    """Convert final quiet/discontinuity evidence into conservative cut spans."""
    duration=float(analysis.get("duration",0.0) or 0.0)
    raw=[]
    for x in (analysis.get("low_volume_candidates",[]) or []):
        raw.append([float(x["start"]),float(x["end"])])
    absolute = analysis.get("absolute_quiet_shadow") or {}
    for x in (absolute.get("extreme_candidates",[]) or []):
        raw.append([float(x["start"]),float(x["end"])])
    for x in (analysis.get("discontinuous_activity_candidates",[]) or []):
        raw.append([float(x["start"]),float(x["end"])])
    raw=[
        [max(0.0,min(duration,a)),max(0.0,min(duration,b))]
        for a,b in raw if float(b)>float(a)
    ]
    raw.sort()
    merged=[]
    for a,b in raw:
        if not merged or a>merged[-1][1]+1e-6:
            merged.append([a,b])
        else:
            merged[-1][1]=max(merged[-1][1],b)

    # Keep the same tiny-island semantics as first-pass v9: a sub-2 s island
    # between two bad regions is not a meaningful retained segment.
    changed=True
    while changed and len(merged)>1:
        changed=False
        out=[];i=0
        while i<len(merged):
            if i<len(merged)-1 and merged[i+1][0]-merged[i][1]<MIN_ISLAND:
                out.append([merged[i][0],merged[i+1][1]])
                i+=2;changed=True
            else:
                out.append(merged[i]);i+=1
        merged=out
    return merged


def _apply_final_standard_cleanup_cuts(path: Path,cuts):
    """Apply already-confirmed final cleanup cuts in-place using qsin joins."""
    path=Path(path)
    duration,sr,ch=probe(path)
    merged=[]
    for a,b in sorted(cuts):
        a=max(0.0,min(float(duration),float(a)))
        b=max(0.0,min(float(duration),float(b)))
        if b<=a:
            continue
        if not merged or a>merged[-1][1]+1e-6:
            merged.append([a,b])
        else:
            merged[-1][1]=max(merged[-1][1],b)
    keep=[];cur=0.0
    for a,b in merged:
        if a-cur>=MIN_KEEP:
            keep.append([cur,a])
        cur=max(cur,b)
    if float(duration)-cur>=MIN_KEEP:
        keep.append([cur,float(duration)])

    if not keep:
        return {
            "applied":False,"reject_all":True,
            "source_duration_before":float(duration),
            "removed_seconds":float(duration),
            "cuts":merged,"keep":[],
        }

    filt=[]
    for i,(a,b) in enumerate(keep):
        filt.append(
            f"[0:a]atrim=start={a:.6f}:end={b:.6f},asetpts=PTS-STARTPTS[k{i}]"
        )
    if len(keep)==1:
        filt.append("[k0]anull[out]")
    else:
        prev="k0"
        for i in range(1,len(keep)):
            d=min(XFADE,(keep[i-1][1]-keep[i-1][0])/3,
                  (keep[i][1]-keep[i][0])/3)
            d=max(.08,d)
            lab=f"x{i}"
            filt.append(
                f"[{prev}][k{i}]acrossfade=d={d:.6f}:c1=qsin:c2=qsin[{lab}]"
            )
            prev=lab
        filt.append(f"[{prev}]anull[out]")
    fp=path.with_suffix(".finalcleanup.filter.txt")
    fp.write_text(";\n".join(filt),encoding="utf-8")
    if path.suffix.lower()==".flac":
        tmp=path.with_name(path.stem+".finalcleanup.tmp.flac")
        codec_args=["-c:a","flac","-compression_level",str(FINAL_FLAC_COMPRESSION)]
    else:
        tmp=path.with_name(path.stem+".finalcleanup.tmp.wav")
        codec_args=["-c:a","pcm_s24le"]
    run_hidden([
        "ffmpeg","-y","-v","error","-i",str(path),
        "-filter_complex_script",str(fp),"-map","[out]",
        *codec_args,"-ar",str(sr),"-ac",str(ch),str(tmp)
    ],check=True)
    tmp.replace(path)
    return {
        "applied":True,"reject_all":False,
        "source_duration_before":float(duration),
        "removed_seconds":sum(b-a for a,b in merged),
        "cuts":merged,"keep":keep,
        "output_duration":float(probe(path)[0]),
    }


def _apply_dual_vocal_keep_segments(path:Path,keep_segments):
    """Render human-calibrated dual-vocal salvage with the standard qsin join."""
    path=Path(path)
    duration,sr,ch=probe(path)
    keep=[]
    for a,b in (keep_segments or []):
        a=max(0.0,min(float(duration),float(a)))
        b=max(0.0,min(float(duration),float(b)))
        if b-a>=8.0:
            keep.append([a,b])
    if not keep:
        return {"applied":False,"reject_all":True,"keep":[]}

    filt=[]
    for i,(a,b) in enumerate(keep):
        filt.append(
            f"[0:a]atrim=start={a:.6f}:end={b:.6f},asetpts=PTS-STARTPTS[k{i}]"
        )
    if len(keep)==1:
        filt.append("[k0]anull[out]")
    else:
        prev="k0"
        for i in range(1,len(keep)):
            d=min(XFADE,(keep[i-1][1]-keep[i-1][0])/3,
                  (keep[i][1]-keep[i][0])/3)
            d=max(.08,d)
            lab=f"x{i}"
            filt.append(
                f"[{prev}][k{i}]acrossfade=d={d:.6f}:c1=qsin:c2=qsin[{lab}]"
            )
            prev=lab
        filt.append(f"[{prev}]anull[out]")

    fp=path.with_suffix(".dualvocal.filter.txt")
    fp.write_text(";\n".join(filt),encoding="utf-8")
    if path.suffix.lower()==".flac":
        tmp=path.with_name(path.stem+".dualvocal.tmp.flac")
        codec_args=["-c:a","flac","-compression_level",str(FINAL_FLAC_COMPRESSION)]
    else:
        tmp=path.with_name(path.stem+".dualvocal.tmp.wav")
        codec_args=["-c:a","pcm_s24le"]
    run_hidden([
        "ffmpeg","-y","-v","error","-i",str(path),
        "-filter_complex_script",str(fp),"-map","[out]",
        *codec_args,"-ar",str(sr),"-ac",str(ch),str(tmp)
    ],check=True)
    tmp.replace(path)
    return {
        "applied":True,"reject_all":False,"keep":keep,
        "source_duration_before":float(duration),
        "output_duration":float(probe(path)[0]),
        "keep_seconds":sum(b-a for a,b in keep),
    }



def _cleanup_keep_intervals(duration,cuts):
    duration=max(0.0,float(duration))
    merged=[]
    for a,b in sorted((float(a),float(b)) for a,b in (cuts or [])):
        a=max(0.0,min(duration,a)); b=max(0.0,min(duration,b))
        if b<=a:
            continue
        if not merged or a>merged[-1][1]+1e-6:
            merged.append([a,b])
        else:
            merged[-1][1]=max(merged[-1][1],b)
    keep=[];cur=0.0
    for a,b in merged:
        if a-cur>=MIN_KEEP:
            keep.append([cur,a])
        cur=max(cur,b)
    if duration-cur>=MIN_KEEP:
        keep.append([cur,duration])
    return merged,keep


def _proxy_keep_to_source_segments(source_segments,keep):
    """Map a hard-joined analysis proxy using the same clock as its audio slices.

    This helper is only for the no-crossfade Standard proxy. A crossfaded
    render can have two contributors at the same output sample; it is kept as
    a chained filter graph, not projected through this one-to-one map.
    """
    sr=SR_ANALYSIS
    keep=sorted(
        (max(0,int(round(float(a)*sr))),max(0,int(round(float(b)*sr))))
        for a,b in keep
    )
    spans=[]
    cursor=0
    for a,b in source_segments:
        sa=max(0,int(round(float(a)*sr)))
        sb=max(sa,int(round(float(b)*sr)))
        next_cursor=cursor+sb-sa
        for ka,kb in keep:
            lo=max(cursor,ka)
            hi=min(next_cursor,kb)
            if hi>lo:
                left=sa+lo-cursor
                right=sa+hi-cursor
                if spans and left<=spans[-1][1]:
                    spans[-1][1]=max(spans[-1][1],right)
                else:
                    spans.append([left,right])
        cursor=next_cursor
    return [[a/sr,b/sr] for a,b in spans]


def _proxy_audio_keep(audio,keep):
    parts=[]
    n=len(audio)
    for a,b in keep:
        i=max(0,min(n,int(round(float(a)*SR_ANALYSIS))))
        j=max(i,min(n,int(round(float(b)*SR_ANALYSIS))))
        if j>i:
            parts.append(audio[i:j])
    if not parts:
        return np.empty(0,dtype=np.float32)
    return np.concatenate(parts).astype(np.float32,copy=False)


def _source_cuts_from_keep_segments(duration,segments):
    duration=max(0.0,float(duration))
    cuts=[];cur=0.0
    for a,b in sorted((float(a),float(b)) for a,b in segments):
        a=max(0.0,min(duration,a)); b=max(a,min(duration,b))
        if a-cur>1e-6:
            cuts.append([cur,a])
        cur=max(cur,b)
    if duration-cur>1e-6:
        cuts.append([cur,duration])
    return cuts


def converge_final_standard_cleanup_audio(audio,auditor=None,
                                           max_passes=FINAL_STANDARD_CLEANUP_LONG_PROXY_MAX_PASSES):
    """Memory-only final cleanup for the v0.7.5 virtual timeline.

    Uses the production quiet/Auditok analysis and qsin-equivalent proxy edits.
    Optional join verification also stays in memory.  The returned stage list
    can be chained into the one final FFmpeg render.
    """
    from virtual_timeline import apply_cuts_crossfade

    current=np.asarray(audio,dtype=np.float32)
    passes=[];stages=[];cleanup_removed=0.0;join_removed=0.0
    analysis_s=0.0;join_s=0.0
    converged=False
    for pi in range(1,int(max_passes)+1):
        t0=time.perf_counter()
        analysis=_analyze_final_standard_cleanup_audio(current)
        analysis_s+=time.perf_counter()-t0
        cuts=_final_standard_cleanup_cuts(analysis)
        rec={
            "pass":pi,"phase":"final_cleanup_virtual_qsin",
            "quiet_count":len(analysis.get("low_volume_candidates",[]) or []),
            "discontinuous_count":len(
                analysis.get("discontinuous_activity_candidates",[]) or []
            ),
            "candidate_count":len(cuts),"cuts":cuts,
            "proxy_duration_before":len(current)/SR_ANALYSIS,
            "applied":False,"removed_seconds":0.0,
        }
        if not cuts:
            passes.append(rec);converged=True;break

        before=len(current)/SR_ANALYSIS
        new_audio,keep,merged=apply_cuts_crossfade(
            current,cuts,SR_ANALYSIS,xfade=XFADE,min_keep=MIN_KEEP
        )
        if not keep:
            passes.append(rec)
            return {
                "engine":"final_cleanup_virtual_qsin_v1",
                "converged":True,"applied":True,"reject_all":True,
                "removed_seconds":before,
                "cleanup_removed_seconds":before,
                "join_removed_seconds":join_removed,
                "passes":passes,"stages":stages,"audio":new_audio,
                "timing_seconds":{"analysis":analysis_s,"join_verify":join_s},
            }
        cut_removed=sum(max(0.0,b-a) for a,b in merged)
        rec["applied"]=True
        rec["removed_seconds"]=cut_removed
        rec["keep"]=keep
        passes.append(rec)
        cleanup_removed+=cut_removed
        stages.append({"kind":"cleanup","cuts":merged,"keep":keep})
        current=new_audio

        if auditor is not None and merged:
            t0=time.perf_counter()
            jr=auditor.converge_joins_audio(
                current,merged,source_duration_before=before,max_rounds=3
            )
            join_s+=time.perf_counter()-t0
            join_removed+=float(jr.get("removed_seconds",0.0) or 0.0)
            for st in jr.get("stages",[]) or []:
                stages.append({
                    "kind":"cleanup_join",
                    "cuts":st.get("cuts",[]) or [],
                    "keep":st.get("keep",[]) or [],
                })
            current=np.asarray(jr.get("audio",current),dtype=np.float32)
            rec["join_convergence"]={
                k:v for k,v in jr.items() if k!="audio"
            }
            if not jr.get("converged",False):
                return {
                    "engine":"final_cleanup_virtual_qsin_v1",
                    "converged":False,"applied":True,"reject_all":False,
                    "removed_seconds":cleanup_removed+join_removed,
                    "cleanup_removed_seconds":cleanup_removed,
                    "join_removed_seconds":join_removed,
                    "passes":passes,"stages":stages,"audio":current,
                    "failure":"join_convergence",
                    "timing_seconds":{"analysis":analysis_s,"join_verify":join_s},
                }

    if not converged:
        t0=time.perf_counter()
        analysis=_analyze_final_standard_cleanup_audio(current)
        analysis_s+=time.perf_counter()-t0
        remaining=_final_standard_cleanup_cuts(analysis)
        passes.append({
            "pass":int(max_passes)+1,
            "phase":"final_cleanup_virtual_qsin_final_verify",
            "quiet_count":len(analysis.get("low_volume_candidates",[]) or []),
            "discontinuous_count":len(
                analysis.get("discontinuous_activity_candidates",[]) or []
            ),
            "candidate_count":len(remaining),"cuts":remaining,
            "proxy_duration_before":len(current)/SR_ANALYSIS,
            "applied":False,"removed_seconds":0.0,
        })
        converged=not bool(remaining)

    return {
        "engine":"final_cleanup_virtual_qsin_v1",
        "converged":bool(converged),"applied":bool(stages),
        "reject_all":False,
        "removed_seconds":cleanup_removed+join_removed,
        "cleanup_removed_seconds":cleanup_removed,
        "join_removed_seconds":join_removed,
        "passes":passes,"stages":stages,"audio":current,
        "final_analysis":analysis,
        "remaining_cuts":[] if converged else remaining,
        "timing_seconds":{"analysis":analysis_s,"join_verify":join_s},
    }


def _converge_final_standard_cleanup_single_pass(path:Path,auditor=None):
    """Fast long-track cleanup: one full analysis, one HQ render, local joins only.

    Quiet/discontinuity authorities are local in time. Removing an already-bad
    span cannot reveal new source audio; only the newly-created joins are novel.
    For long products, avoid repeatedly rebuilding and rescanning the full
    timeline. Strict historical convergence remains available by disabling
    ASMR_LONG_CLEANUP_SINGLE_PASS.
    """
    path=Path(path)
    t_all=time.perf_counter()
    t0=time.perf_counter()
    audio=decode_analysis(path)
    decode_s=time.perf_counter()-t0
    source_duration=len(audio)/SR_ANALYSIS

    t0=time.perf_counter()
    analysis=_analyze_final_standard_cleanup_audio(audio)
    analysis_s=time.perf_counter()-t0
    cuts=_final_standard_cleanup_cuts(analysis)
    base={
        "engine":"final_quiet_auditok_discontinuity_long_single_pass_v1",
        "long_single_pass":True,
        "verification_scope":"single_fulltrack_cleanup_plus_local_join",
        "source_duration_before":float(source_duration),
        "passes":[{
            "pass":1,
            "phase":"final_cleanup_single_fulltrack",
            "quiet_count":len(analysis.get("low_volume_candidates",[]) or []),
            "discontinuous_count":len(
                analysis.get("discontinuous_activity_candidates",[]) or []
            ),
            "candidate_count":len(cuts),
            "cuts":cuts,
        }],
        "final_analysis":analysis,
    }
    if not cuts:
        return {
            **base,"converged":True,"applied":False,"reject_all":False,
            "removed_seconds":0.0,"cleanup_removed_seconds":0.0,
            "join_removed_seconds":0.0,"high_quality_renders":0,
            "timing_seconds":{
                "decode":decode_s,"analysis":analysis_s,"render":0.0,
                "join_verify":0.0,"total":time.perf_counter()-t_all,
            },
        }

    t0=time.perf_counter()
    applied=_apply_final_standard_cleanup_cuts(path,cuts)
    render_s=time.perf_counter()-t0
    if applied.get("reject_all",False):
        return {
            **base,"converged":True,"applied":True,"reject_all":True,
            "removed_seconds":float(source_duration),
            "cleanup_removed_seconds":float(source_duration),
            "join_removed_seconds":0.0,"high_quality_renders":1,
            "timing_seconds":{
                "decode":decode_s,"analysis":analysis_s,"render":render_s,
                "join_verify":0.0,"total":time.perf_counter()-t_all,
            },
        }

    join={"converged":True,"removed_seconds":0.0,"rounds":[]}
    join_s=0.0
    if auditor is not None:
        t0=time.perf_counter()
        join=auditor.converge_joins(path,cuts,source_duration,max_rounds=3)
        join_s=time.perf_counter()-t0
    cleanup_removed=float(applied.get("removed_seconds",0.0) or 0.0)
    join_removed=float(join.get("removed_seconds",0.0) or 0.0)
    return {
        **base,
        "converged":bool(join.get("converged",True)),
        "applied":True,"reject_all":False,
        "removed_seconds":cleanup_removed+join_removed,
        "cleanup_removed_seconds":cleanup_removed,
        "join_removed_seconds":join_removed,
        "source_cuts":cuts,
        "join_convergence":join,
        "remaining_cuts":[],
        "high_quality_renders":1,
        "timing_seconds":{
            "decode":decode_s,"analysis":analysis_s,"render":render_s,
            "join_verify":join_s,"total":time.perf_counter()-t_all,
        },
    }


def _converge_final_standard_cleanup_proxy(path:Path,auditor=None,
                                           max_passes=FINAL_STANDARD_CLEANUP_LONG_PROXY_MAX_PASSES):
    """Converge long-track cleanup in 16 kHz memory, then render high quality once.

    Each proxy pass uses the same quiet/Auditok authorities as the legacy path.
    The only approximation is that intermediate proxy joins have no qsin
    crossfade.  A mandatory real-output verification catches any difference,
    with at most one high-quality correction render.
    """
    path=Path(path)
    t_all=time.perf_counter()
    t0=time.perf_counter()
    original_audio=decode_analysis(path)
    initial_decode_s=time.perf_counter()-t0
    source_duration=len(original_audio)/SR_ANALYSIS
    proxy=np.asarray(original_audio,dtype=np.float32)
    source_segments=[[0.0,source_duration]]
    passes=[]
    converged=False
    proxy_analysis_s=0.0

    for pi in range(1,int(max_passes)+1):
        t0=time.perf_counter()
        analysis=_analyze_final_standard_cleanup_audio(proxy)
        proxy_analysis_s+=time.perf_counter()-t0
        cuts=_final_standard_cleanup_cuts(analysis)
        rec={
            "pass":pi,
            "phase":"final_cleanup_proxy_converge",
            "quiet_count":len(analysis.get("low_volume_candidates",[]) or []),
            "discontinuous_count":len(
                analysis.get("discontinuous_activity_candidates",[]) or []
            ),
            "candidate_count":len(cuts),
            "cuts":cuts,
            "proxy_duration_before":len(proxy)/SR_ANALYSIS,
            "applied":False,
            "removed_seconds":0.0,
        }
        if not cuts:
            passes.append(rec)
            converged=True
            break

        merged,keep=_cleanup_keep_intervals(len(proxy)/SR_ANALYSIS,cuts)
        removed=max(
            0.0,len(proxy)/SR_ANALYSIS-sum(max(0.0,b-a) for a,b in keep)
        )
        rec["applied"]=True
        rec["removed_seconds"]=removed
        passes.append(rec)
        if not keep:
            return {
                "engine":"final_quiet_auditok_discontinuity_proxy_converge_v1",
                "long_proxy":True,"max_edit_passes":int(max_passes),
                "converged":True,"applied":True,"reject_all":True,
                "removed_seconds":source_duration,
                "cleanup_removed_seconds":source_duration,
                "join_removed_seconds":0.0,
                "passes":passes,"high_quality_renders":0,
                "timing_seconds":{"total":time.perf_counter()-t_all},
            }
        source_segments=_proxy_keep_to_source_segments(source_segments,keep)
        proxy=_proxy_audio_keep(proxy,keep)

    if not converged:
        # One read-only proxy verification beyond the edit budget.
        t0=time.perf_counter()
        analysis=_analyze_final_standard_cleanup_audio(proxy)
        proxy_analysis_s+=time.perf_counter()-t0
        cuts=_final_standard_cleanup_cuts(analysis)
        passes.append({
            "pass":int(max_passes)+1,
            "phase":"final_cleanup_proxy_final_verification",
            "quiet_count":len(analysis.get("low_volume_candidates",[]) or []),
            "discontinuous_count":len(
                analysis.get("discontinuous_activity_candidates",[]) or []
            ),
            "candidate_count":len(cuts),"cuts":cuts,
            "proxy_duration_before":len(proxy)/SR_ANALYSIS,
            "applied":False,"removed_seconds":0.0,
        })
        if cuts:
            return {
                "engine":"final_quiet_auditok_discontinuity_proxy_converge_v1",
                "long_proxy":True,"max_edit_passes":int(max_passes),
                "converged":False,"applied":bool(source_segments),
                "reject_all":False,
                "removed_seconds":source_duration-len(proxy)/SR_ANALYSIS,
                "cleanup_removed_seconds":source_duration-len(proxy)/SR_ANALYSIS,
                "join_removed_seconds":0.0,"passes":passes,
                "remaining_cuts":cuts,"high_quality_renders":0,
                "timing_seconds":{"total":time.perf_counter()-t_all},
            }
        converged=True

    source_cuts=_source_cuts_from_keep_segments(source_duration,source_segments)
    if not source_cuts:
        return {
            "engine":"final_quiet_auditok_discontinuity_proxy_converge_v1",
            "long_proxy":True,"max_edit_passes":int(max_passes),
            "converged":True,"applied":False,"reject_all":False,
            "removed_seconds":0.0,"cleanup_removed_seconds":0.0,
            "join_removed_seconds":0.0,"passes":passes,
            "high_quality_renders":0,
            "timing_seconds":{"total":time.perf_counter()-t_all},
        }

    t0=time.perf_counter()
    applied=_apply_final_standard_cleanup_cuts(path,source_cuts)
    render_s=time.perf_counter()-t0
    if applied.get("reject_all",False):
        return {
            "engine":"final_quiet_auditok_discontinuity_proxy_converge_v1",
            "long_proxy":True,"max_edit_passes":int(max_passes),
            "converged":True,"applied":True,"reject_all":True,
            "removed_seconds":source_duration,
            "cleanup_removed_seconds":source_duration,
            "join_removed_seconds":0.0,"passes":passes,
            "high_quality_renders":1,
            "timing_seconds":{"render":render_s,"total":time.perf_counter()-t_all},
        }

    join_removed=0.0
    join_verify_s=0.0
    join_result={"converged":True,"removed_seconds":0.0,"rounds":[]}
    if auditor is not None and source_cuts:
        t0=time.perf_counter()
        join_result=auditor.converge_joins(
            path,source_cuts,source_duration,max_rounds=3
        )
        join_verify_s=time.perf_counter()-t0
        join_removed=float(join_result.get("removed_seconds",0.0) or 0.0)
        if not join_result.get("converged",False):
            return {
                "engine":"final_quiet_auditok_discontinuity_proxy_converge_v1",
                "long_proxy":True,"max_edit_passes":int(max_passes),
                "converged":False,"applied":True,"reject_all":False,
                "removed_seconds":float(applied.get("removed_seconds",0.0))+join_removed,
                "cleanup_removed_seconds":float(applied.get("removed_seconds",0.0)),
                "join_removed_seconds":join_removed,"passes":passes,
                "failure":"join_convergence","join_convergence":join_result,
                "high_quality_renders":1,
                "timing_seconds":{"render":render_s,"total":time.perf_counter()-t_all},
            }

    # Mandatory verification on the real, crossfaded output.
    t0=time.perf_counter()
    real_analysis=analyze_final_standard_cleanup(path)
    real_verify_s=time.perf_counter()-t0
    remaining=_final_standard_cleanup_cuts(real_analysis)
    correction=None
    correction_removed=0.0
    correction_join_s=0.0
    high_quality_renders=1
    correction_join={"converged":True,"removed_seconds":0.0,"rounds":[]}
    if remaining:
        before=float(probe(path)[0])
        t1=time.perf_counter()
        correction=_apply_final_standard_cleanup_cuts(path,remaining)
        render_s+=time.perf_counter()-t1
        correction_removed=float(correction.get("removed_seconds",0.0) or 0.0)
        high_quality_renders+=1
        if correction.get("reject_all",False):
            return {
                "engine":"final_quiet_auditok_discontinuity_proxy_converge_v1",
                "long_proxy":True,"max_edit_passes":int(max_passes),
                "converged":True,"applied":True,"reject_all":True,
                "removed_seconds":source_duration,
                "cleanup_removed_seconds":source_duration,
                "join_removed_seconds":join_removed,"passes":passes,
                "real_output_correction":correction,
                "high_quality_renders":high_quality_renders,
                "timing_seconds":{"render":render_s,"total":time.perf_counter()-t_all},
            }
        if auditor is not None:
            t0=time.perf_counter()
            correction_join=auditor.converge_joins(
                path,remaining,before,max_rounds=3
            )
            correction_join_s=time.perf_counter()-t0
            join_removed+=float(correction_join.get("removed_seconds",0.0) or 0.0)

    final_verify_s=0.0
    if correction is None:
        # real_analysis already verified the exact crossfaded output.
        final_analysis=real_analysis
        final_cuts=[]
    else:
        t0=time.perf_counter()
        final_analysis=analyze_final_standard_cleanup(path)
        final_verify_s=time.perf_counter()-t0
        final_cuts=_final_standard_cleanup_cuts(final_analysis)
    final_converged=(not final_cuts
                     and bool(correction_join.get("converged",True)))
    cleanup_removed=float(applied.get("removed_seconds",0.0) or 0.0)+correction_removed
    return {
        "engine":"final_quiet_auditok_discontinuity_proxy_converge_v1",
        "long_proxy":True,"max_edit_passes":int(max_passes),
        "converged":bool(final_converged),
        "applied":True,"reject_all":False,
        "removed_seconds":cleanup_removed+join_removed,
        "cleanup_removed_seconds":cleanup_removed,
        "join_removed_seconds":join_removed,
        "passes":passes,
        "source_cuts":source_cuts,
        "join_convergence":join_result,
        "real_output_correction":correction,
        "real_output_correction_join":correction_join,
        "final_analysis":final_analysis,
        "remaining_cuts":final_cuts,
        "high_quality_renders":high_quality_renders,
        "timing_seconds":{
            "initial_decode":initial_decode_s,
            "proxy_analysis":proxy_analysis_s,
            "render":render_s,
            "join_verify":join_verify_s,
            "real_verify":real_verify_s,
            "correction_join":correction_join_s,
            "final_verify":final_verify_s,
            "total":time.perf_counter()-t_all,
        },
    }


def converge_final_standard_cleanup(path: Path,auditor=None,
                                    max_passes=FINAL_STANDARD_CLEANUP_MAX_PASSES):
    """Converge post-speech quiet/discontinuity cleanup to a zero-candidate pass."""
    path=Path(path)
    passes=[]
    cleanup_removed=0.0
    join_removed=0.0
    try:
        initial_duration=float(probe(path)[0])
    except Exception:
        initial_duration=0.0
    if initial_duration>=FINAL_STANDARD_CLEANUP_LONG_MIN_S:
        if FINAL_STANDARD_CLEANUP_LONG_SINGLE_PASS_ENABLED:
            return _converge_final_standard_cleanup_single_pass(
                path,auditor=auditor
            )
        if FINAL_STANDARD_CLEANUP_LONG_PROXY_ENABLED:
            return _converge_final_standard_cleanup_proxy(
                path,auditor=auditor,
                max_passes=FINAL_STANDARD_CLEANUP_LONG_PROXY_MAX_PASSES
            )
    effective_max_passes=int(max_passes)
    for pi in range(1,effective_max_passes+1):
        analysis=analyze_final_standard_cleanup(path)
        cuts=_final_standard_cleanup_cuts(analysis)
        rec={
            "pass":pi,
            "phase":"final_quiet_discontinuity_converge",
            "quiet_count":len(analysis.get("low_volume_candidates",[]) or []),
            "discontinuous_count":len(
                analysis.get("discontinuous_activity_candidates",[]) or []
            ),
            "candidate_count":len(cuts),
            "cuts":cuts,
        }
        if not cuts:
            rec.update({"applied":False,"removed_seconds":0.0})
            passes.append(rec)
            return {
                "engine":"final_quiet_auditok_discontinuity_converge_v2",
                "max_edit_passes":int(FINAL_STANDARD_CLEANUP_MAX_PASSES),
                "converged":True,"applied":bool(cleanup_removed or join_removed),
                "reject_all":False,
                "removed_seconds":cleanup_removed+join_removed,
                "cleanup_removed_seconds":cleanup_removed,
                "join_removed_seconds":join_removed,
                "passes":passes,
                "final_analysis":analysis,
            }

        applied=_apply_final_standard_cleanup_cuts(path,cuts)
        rec.update({
            "applied":bool(applied.get("applied",False)),
            "removed_seconds":float(applied.get("removed_seconds",0.0)),
            "source_duration_before":applied.get("source_duration_before"),
            "output_duration":applied.get("output_duration"),
            "applied_cuts":applied.get("cuts",[]),
        })
        passes.append(rec)
        cleanup_removed+=float(applied.get("removed_seconds",0.0))
        if applied.get("reject_all",False):
            return {
                "engine":"final_quiet_auditok_discontinuity_converge_v2",
                "max_edit_passes":int(effective_max_passes),
                "converged":True,"applied":True,"reject_all":True,
                "removed_seconds":float(applied.get("source_duration_before",0.0)),
                "cleanup_removed_seconds":float(applied.get("source_duration_before",0.0)),
                "join_removed_seconds":join_removed,
                "passes":passes,"final_analysis":analysis,
            }

        if auditor is not None:
            source_before=float(applied.get("source_duration_before",0.0) or 0.0)
            creates_join=any(
                float(a)>1e-6 and float(b)<source_before-1e-6
                for a,b in (applied.get("cuts",[]) or [])
            )
            if creates_join:
                jc=auditor.converge_joins(
                    path,applied.get("cuts",[]),
                    source_before,max_rounds=3
                )
            else:
                jc={
                    "converged":True,"removed_seconds":0.0,"rounds":[],
                    "skipped":"no_internal_join_created",
                }
            rec["join_convergence"]=jc
            join_removed+=float(jc.get("removed_seconds",0.0))
            if not jc.get("converged",False):
                return {
                    "engine":"final_quiet_auditok_discontinuity_converge_v2",
                    "max_edit_passes":int(effective_max_passes),
                    "converged":False,"applied":True,"reject_all":False,
                    "removed_seconds":cleanup_removed+join_removed,
                    "cleanup_removed_seconds":cleanup_removed,
                    "join_removed_seconds":join_removed,
                    "passes":passes,
                    "failure":"join_convergence",
                }

    # Mandatory non-destructive final verification after the edit cap.
    analysis=analyze_final_standard_cleanup(path)
    cuts=_final_standard_cleanup_cuts(analysis)
    passes.append({
        "pass":int(effective_max_passes)+1,
        "phase":"final_quiet_discontinuity_final_verification",
        "quiet_count":len(analysis.get("low_volume_candidates",[]) or []),
        "discontinuous_count":len(
            analysis.get("discontinuous_activity_candidates",[]) or []
        ),
        "candidate_count":len(cuts),
        "cuts":cuts,"applied":False,"removed_seconds":0.0,
    })
    return {
        "engine":"final_quiet_auditok_discontinuity_converge_v2",
        "max_edit_passes":int(effective_max_passes),
        "converged":not bool(cuts),
        "applied":bool(cleanup_removed or join_removed),
        "reject_all":False,
        "removed_seconds":cleanup_removed+join_removed,
        "cleanup_removed_seconds":cleanup_removed,
        "join_removed_seconds":join_removed,
        "passes":passes,
        "final_analysis":analysis,
        "remaining_cuts":cuts,
    }



class Processor:
    def __init__(self, log=print):
        self.log=log
        # Standard mode no longer grants Silero destructive authority.  Keep it
        # lazy and load it only when aggressive mode actually requests VAD.
        self.vad=None

    def detect(self, audio):
        # Only Aggressive mode grants the Silero path authority. Ordinary
        # NextGen can consume a verified decision cache without touching Torch.
        import torch
        from silero_vad import load_silero_vad, get_speech_timestamps
        if self.vad is None:
            self.vad=load_silero_vad(onnx=True)
        x=torch.from_numpy(audio.copy())
        st=get_speech_timestamps(
            x,self.vad,threshold=VAD_THRESHOLD,sampling_rate=SR_ANALYSIS,
            min_speech_duration_ms=MIN_SPEECH_MS,
            min_silence_duration_ms=MIN_SILENCE_MS,
            speech_pad_ms=SPEECH_PAD_MS,return_seconds=True
        )
        return [{"start":float(z["start"]),"end":float(z["end"])} for z in st]

    def process(self, src: Path, out_dir: Path, extra_semantic=None, artifact_base=None,
                mode="standard", protected_target_windows=None, virtual_mode=False):
        src=src.resolve()
        out_dir.mkdir(parents=True,exist_ok=True)
        artifact_base=artifact_base or src.stem
        duration,sample_rate,channels=probe(src)
        self.log(f"分析: {src.name}  ({duration/60:.1f} 分钟)")
        audio=decode_analysis(src)
        dur=len(audio)/SR_ANALYSIS
        # Standard mode is content-agnostic: first pass removes only
        # sustained perceptual quiet. Dense real language is handled later
        # by Base+Small Whisper.
        segs=self.detect(audio) if mode=="aggressive" else []
        feat=feature_builder(audio)

        hop=int(.5*SR_ANALYSIS)
        times=[]; rms=[]
        for i in range(0,len(audio)-hop+1,hop):
            y=audio[i:i+hop]
            times.append((i+hop/2)/SR_ANALYSIS)
            rms.append(float(np.sqrt(np.mean(y*y)+1e-12)))
        speechmask=np.array([any(z["start"]<=t<z["end"] for z in segs) for t in times])
        non=np.array([r for r,m in zip(rms,speechmask) if not m])
        if len(non)<4:
            q10=q20=q25=q30=q90=float(np.median(rms)) if rms else 1e-6
        else:
            q10,q20,q25,q30,q90=map(float,np.quantile(non,[.10,.20,.25,.30,.90]))
        # Adaptive quiet floor: avoids short files defining "quiet" from silence alone.
        quiet_thr=max(q20, q90*0.10)
        low_med_limit=max(q10*0.90, q90*0.025)
        low_q75_limit=max(q25, q90*0.12)
        tail_med_limit=max(q10*0.75, q90*0.015)

        raw=[]
        low_volume_regions=[]
        discontinuous_regions=[]

        # Standard first pass removes sustained quiet and locally
        # discontinuous activity. Both are independent of the target subtype.
        if mode=="standard":
            low_volume_regions=find_standard_low_volume_regions(
                times,rms,dur,q90,protected_target_windows
            )
            discontinuous_proposals=find_standard_discontinuous_regions(
                times,rms,dur
            )
            discontinuous_confirmed=confirm_standard_discontinuous_regions_auditok(
                audio,discontinuous_proposals
            )
            discontinuous_regions=refine_standard_discontinuous_regions_auditok(
                audio,discontinuous_confirmed
            )
            raw.extend(low_volume_regions)
            raw.extend(discontinuous_regions)

        # A. long / dense speech
        groups=[]; cur=[]
        for z in segs:
            if not cur or z["start"]-cur[-1]["end"]<=GROUP_GAP:
                cur.append(z)
            else:
                groups.append(cur); cur=[z]
        if cur: groups.append(cur)
        for gi,g in enumerate(groups):
            a=g[0]["start"]; b=g[-1]["end"]; span=b-a
            speech=sum(z["end"]-z["start"] for z in g)
            ratio=speech/span if span else 1.0
            longest=max(z["end"]-z["start"] for z in g)
            if longest>=LONG_SINGLE or (span>=DENSE_SPAN and speech>=DENSE_SPEECH and ratio>=DENSE_RATIO):
                raw.append({"start":a,"end":b,"type":"long_or_dense",
                            "group":gi,"span":span,"speech":speech,
                            "ratio":ratio,"longest":longest})

        # A1b. Short but speech-dense blocks. This catches cases where one tiny
        # VAD segment is missed and a conversational block gets split just below
        # the normal dense-span threshold.
        sdgroups=[]; cur=[]
        for z in segs:
            if not cur or z["start"]-cur[-1]["end"]<=SHORT_DENSE_GAP:
                cur.append(z)
            else:
                sdgroups.append(cur); cur=[z]
        if cur: sdgroups.append(cur)
        for gi,g in enumerate(sdgroups):
            a=g[0]["start"]; b=g[-1]["end"]; span=b-a
            speech=sum(z["end"]-z["start"] for z in g)
            ratio=speech/span if span else 1.0
            if (SHORT_DENSE_MIN_SPAN<=span<=SHORT_DENSE_MAX_SPAN and
                speech>=SHORT_DENSE_MIN_SPEECH and ratio>=SHORT_DENSE_MIN_RATIO):
                raw.append({"start":a,"end":b,"type":"short_dense",
                            "group":gi,"span":span,"speech":speech,
                            "ratio":ratio,"segments":len(g)})

        # A2. intermittent long speech: individual remarks may be short, but the
        # whole stretch behaves like one long conversation.
        igroups=[]; cur=[]
        for z in segs:
            if not cur or z["start"]-cur[-1]["end"]<=INTERMITTENT_GAP:
                cur.append(z)
            else:
                igroups.append(cur); cur=[z]
        if cur: igroups.append(cur)
        for gi,g in enumerate(igroups):
            a=g[0]["start"]; b=g[-1]["end"]; span=b-a
            speech=sum(z["end"]-z["start"] for z in g)
            ratio=speech/span if span else 1.0
            if span>=INTERMITTENT_MIN_SPAN and speech>=INTERMITTENT_MIN_SPEECH and ratio>=INTERMITTENT_MIN_RATIO:
                # If a long quiet run immediately precedes the conversation,
                # absorb it as low-value lead-in. This catches "quiet + talking"
                # stretches such as the 14:12 case without deleting isolated short remarks.
                lo=max(0.0,a-INTERMITTENT_LEADIN_LOOKBACK)
                ids=[k for k,t in enumerate(times) if lo<=t<a]
                run_start=None; best_start=None; count=0
                need=max(1,int(round(INTERMITTENT_QUIET_RUN/.5)))
                for k in ids:
                    if rms[k] <= quiet_thr:
                        if run_start is None: run_start=times[k]-.25
                        count+=1
                    else:
                        if count>=need: best_start=run_start
                        run_start=None; count=0
                if count>=need: best_start=run_start
                if best_start is not None:
                    a=max(lo,float(best_start))
                raw.append({"start":a,"end":b,"type":"intermittent_long",
                            "group":gi,"span":span,"speech":speech,"ratio":ratio,
                            "segments":len(g)})

        # A3. Long low-activity / near-silent stretches are destructive
        # only in aggressive mode.  In standard mode quiet/soft audio may still
        # contain subtle licking and must be decided by the target timeline.
        q40=float(np.quantile(non,.40)) if len(non)>=4 else q30
        if mode=="aggressive":
            bins=[]
            W=LOW_ACTIVITY_WINDOW
            for st in np.arange(0,dur,W):
                en=min(st+W,dur)
                ids=[k for k,t in enumerate(times) if st<=t<en]
                if not ids: continue
                vals=np.array([rms[k] for k in ids])
                speech=0.0
                for z in segs:
                    lo=max(st,z["start"]); hi=min(en,z["end"])
                    if hi>lo: speech+=hi-lo
                active_frac=float(np.mean(vals>=q30))
                med=float(np.median(vals))
                low=(speech<=LOW_ACTIVITY_MAX_SPEECH_PER_WINDOW and
                     med<=q30 and active_frac<=LOW_ACTIVITY_MAX_ACTIVE_FRAC)
                bridge=(speech<=0.05 and med<=q40 and
                        active_frac<=LOW_ACTIVITY_BRIDGE_MAX_ACTIVE_FRAC)
                bins.append({"start":float(st),"end":float(en),"low":low,
                             "bridge":bridge,"speech":speech,"median_rms":med,
                             "active_frac":active_frac})
            i=0
            while i<len(bins):
                if not bins[i]["low"]:
                    i+=1; continue
                j=i; low_count=0; bridge_count=0
                while j<len(bins):
                    if bins[j]["low"]:
                        low_count+=1; j+=1; continue
                    if bins[j]["bridge"] and bridge_count<1 and j+1<len(bins) and bins[j+1]["low"]:
                        bridge_count+=1; j+=1; continue
                    break
                a=bins[i]["start"]; b=bins[j-1]["end"]
                if b-a>=LOW_ACTIVITY_MIN_REGION and low_count>=3:
                    raw.append({"start":a,"end":b,"type":"long_low_activity",
                                "span":b-a,"low_windows":low_count,
                                "bridge_windows":bridge_count})
                i=max(j,i+1)

        # A4. Aggressive-mode near-silence / low-activity pruning.
        # Use short 4s bins, require very little VAD speech and low RMS, and
        # merge a single slightly-more-active bridge. Natural boundary search
        # later moves the actual cut away from audible transients.
        if mode=="aggressive":
            abins=[]
            W=AGGR_QUIET_WINDOW
            aggr_thr=max(q20, q90*0.08)
            aggr_bridge_thr=max(q30, q90*0.12)
            # Do not use q30 directly with >= for activity: exact digital
            # silence can equal the lower quantile and be miscounted active.
            aggr_active_level=max(q40, q90*0.08)
            for st in np.arange(0,dur,W):
                en=min(st+W,dur)
                ids=[k for k,t in enumerate(times) if st<=t<en]
                if not ids: continue
                vals=np.array([rms[k] for k in ids])
                speech=0.0
                for z in segs:
                    lo=max(st,z["start"]); hi=min(en,z["end"])
                    if hi>lo: speech+=hi-lo
                active_frac=float(np.mean(vals>aggr_active_level))
                med=float(np.median(vals))
                low=(speech<=AGGR_QUIET_MAX_SPEECH_PER_WINDOW and
                     med<=aggr_thr and
                     active_frac<=AGGR_QUIET_MAX_ACTIVE_FRAC)
                bridge=(speech<=0.10 and
                        med<=aggr_bridge_thr and
                        active_frac<=AGGR_QUIET_BRIDGE_MAX_ACTIVE_FRAC)
                abins.append({"start":float(st),"end":float(en),
                              "low":low,"bridge":bridge,"speech":speech,
                              "median_rms":med,"active_frac":active_frac})
            i=0
            while i<len(abins):
                if not abins[i]["low"]:
                    i+=1; continue
                j=i; low_count=0; bridge_count=0
                while j<len(abins):
                    if abins[j]["low"]:
                        low_count+=1; j+=1; continue
                    if (abins[j]["bridge"] and bridge_count<1 and
                        j+1<len(abins) and abins[j+1]["low"]):
                        bridge_count+=1; j+=1; continue
                    break
                a=abins[i]["start"]; b=abins[j-1]["end"]
                span=b-a
                edge=(a<=1e-6 or b>=dur-1e-6)
                need=AGGR_QUIET_EDGE_MIN if edge else AGGR_QUIET_MIN_REGION
                if span>=need and low_count>=2:
                    raw.append({
                        "start":a,"end":b,"type":"aggressive_quiet",
                        "span":span,"low_windows":low_count,
                        "bridge_windows":bridge_count,
                        "threshold_rms":aggr_thr,
                    })
                i=max(j,i+1)

        # B. short remarks with almost only quiet in between
        lowwins=[]
        n=len(segs)
        for i in range(n):
            speech=0.0
            for j in range(i,n):
                if j>i and segs[j]["start"]-segs[j-1]["end"]>LOW_GAP:
                    break
                speech+=segs[j]["end"]-segs[j]["start"]
                a=segs[i]["start"]; b=segs[j]["end"]; span=b-a
                if span<LOW_MIN_SPAN or speech<LOW_MIN_SPEECH: continue
                ids=[k for k,t in enumerate(times) if a<=t<b and not speechmask[k]]
                if len(ids)<2: continue
                rr=np.array([rms[k] for k in ids])
                med=float(np.median(rr)); r75=float(np.quantile(rr,.75))
                qf=float(np.mean(rr<quiet_thr))
                if qf>=LOW_QUIET_FRAC and med<=low_med_limit and r75<=low_q75_limit:
                    lowwins.append({"start":a,"end":b,"type":"speech_plus_quiet",
                                    "span":span,"speech":speech,"ratio":speech/span,
                                    "non_speech_median_rms":med,
                                    "non_speech_q75_rms":r75,
                                    "quiet_fraction":qf,
                                    "speech_i":i,"speech_j":j})
        for x in merge_regions(lowwins):
            best=max(x["reasons"],key=lambda r:(r["quiet_fraction"],r["span"]))
            raw.append({"start":x["start"],"end":x["end"],
                        "type":"speech_plus_quiet_union",
                        "windows":len(x["reasons"]),"best":best})

        semantic=merge_regions(raw)

        # prefix extension: quiet lead-in before low-value speech+quiet region
        for r in semantic:
            types={q["type"] for q in r["reasons"]}
            if r["start"]<=6.0 and "speech_plus_quiet_union" in types:
                ids=[k for k,t in enumerate(times) if 0<=t<r["start"]]
                if ids and float(np.median([rms[k] for k in ids]))<=quiet_thr:
                    r["start"]=0.0
                    r["prefix_extended"]=True

        # tail special rule
        tail_candidates=[]
        for z0 in segs:
            a=z0["start"]
            if a < dur-TAIL_LOOKBACK: continue
            span=dur-a
            if span<8 or span>TAIL_MAX_SPAN: continue
            speech=0.0
            for z in segs:
                lo=max(a,z["start"]); hi=min(dur,z["end"])
                if hi>lo: speech+=hi-lo
            ids=[k for k,t in enumerate(times) if a<=t<dur and not speechmask[k]]
            if len(ids)<2: continue
            rr=np.array([rms[k] for k in ids])
            med=float(np.median(rr)); qf=float(np.mean(rr<quiet_thr))
            if speech>=TAIL_MIN_SPEECH and med<=tail_med_limit and qf>=TAIL_MIN_QUIET_FRAC:
                tail_candidates.append({"start":a,"speech":speech,"span":span,
                                        "median_rms":med,"quiet_frac":qf})
        if tail_candidates:
            best=min(tail_candidates,key=lambda x:x["start"])
            semantic.append({"start":best["start"],"end":dur,
                             "reasons":[{"type":"tail_speech_plus_quiet","detail":best}]})

        # Optional long regions with no substantive target ASMR, supplied by
        # the CLAP reference-gap audit. They share the same natural-boundary
        # search and qsin crossfade path as speech cuts.
        for x in (extra_semantic or []):
            a=max(0.0,float(x.get("start",0.0)))
            b=min(dur,float(x.get("end",dur)))
            detail=dict(x.get("detail",{}) or {})

            # If a broad CLAP prefix ends only a few seconds after the measured
            # sparse->continuous transition, cap the semantic prefix at that
            # transition.  This preserves the start of a human-labelled oil
            # texture while leaving ordinary file-number prefixes alone.
            if mode=="standard" and a<=1e-6 and discontinuous_regions:
                nearby=[
                    d for d in discontinuous_regions
                    if float(d["end"])<=b+1e-6
                    and 0.0<=b-float(d["end"])<=6.0
                ]
                if nearby:
                    trans=max(float(d["end"]) for d in nearby)
                    if trans<b:
                        detail["prefix_transition_cap_from"]=b
                        detail["prefix_transition_cap_to"]=trans
                        b=trans

            if b-a>=MIN_KEEP:
                semantic.append({
                    "start":a,"end":b,
                    "reasons":[{
                        "type":x.get("type","long_no_substantive_target"),
                        "detail":detail,
                    }],
                })

        semantic=merge_regions([{"start":x["start"],"end":x["end"],"type":"semantic","detail":x} for x in semantic])

        # Standard target-gap edits should stay close to the semantic
        # boundary.  The old +/-5.5 s search could swallow adjacent licking.
        # Aggressive mode keeps the wider search for stronger cleanup.
        search_radius=2.5 if mode=="standard" else SEARCH

        def candidates(lo,hi,bound):
            lo=max(0,lo); hi=min(dur,hi); rows=[]
            for t in np.arange(lo,hi+1e-9,STEP):
                fr=feat(float(t))
                if fr:
                    rv,f=fr
                    rows.append((float(t),rv,f,abs(float(t)-bound)))
            if not rows:return []
            vals=np.array([r[1] for r in rows])
            q=float(np.quantile(vals,.55))
            return [r for r in rows if r[1]<=q or r[3]<=.35]

        def choose_pair(a,b,radius=None):
            radius=float(search_radius if radius is None else radius)
            radius=max(0.35,radius)
            if a<=1e-6:
                R=candidates(b+.10,b+radius,b)
                if not R:return 0.0,min(dur,b+.18),{"fallback":True,"edge":"prefix"}
                vals=np.array([r[1] for r in R]); mn,mx=vals.min(),vals.max()
                best=min(R,key=lambda r:1.25*((r[1]-mn)/(mx-mn+1e-9))+.35*(r[3]/radius))
                return 0.0,best[0],{"fallback":False,"edge":"prefix","right_rms":best[1]}
            if b>=dur-1e-6:
                # For suffix: search for deep quiet valley before semantic start.
                L=candidates(a-min(5.0,radius),a+.20,a)
                if not L:return max(0,a-.18),dur,{"fallback":True,"edge":"suffix"}
                vals=np.array([r[1] for r in L]); mn,mx=vals.min(),vals.max()
                # Prefer later locations among points close to minimum.
                good=[r for r in L if r[1]<=mn*1.20+1e-8]
                best=max(good,key=lambda r:r[0]) if good else min(L,key=lambda r:r[1])
                return best[0],dur,{"fallback":False,"edge":"suffix","left_rms":best[1]}
            L=candidates(a-radius,a-.10,a); R=candidates(b+.10,b+radius,b)
            if not L or not R:
                return max(0,a-.18),min(dur,b+.18),{"fallback":True}
            er=[r[1] for r in L+R]; mn=min(er); mx=max(er)
            def en(v):return (v-mn)/(mx-mn+1e-9)
            rf=np.stack([r[2] for r in R]); rn=np.linalg.norm(rf,axis=1)+1e-9
            re=np.array([en(r[1]) for r in R]); rp=np.array([r[3]/radius for r in R])
            best=None
            for l in L:
                lf=l[2]
                spec=1-(rf@lf)/((np.linalg.norm(lf)+1e-9)*rn)
                sc=1.25*(en(l[1])+re)+2.6*spec+.30*((l[3]/radius)+rp)/2
                j=int(np.argmin(sc)); cur=(float(sc[j]),l,R[j],float(spec[j]))
                if best is None or cur[0]<best[0]: best=cur
            _,l,r,sd=best
            return l[0],r[0],{"fallback":False,"spectral_distance":sd,
                              "left_rms":l[1],"right_rms":r[1]}

        def leaf_reason_types(obj):
            found=set()
            if isinstance(obj,dict):
                typ=obj.get("type")
                if typ and typ!="semantic":
                    found.add(str(typ))
                for q in obj.get("reasons",[]) or []:
                    found.update(leaf_reason_types(q))
                detail=obj.get("detail")
                if isinstance(detail,dict):
                    found.update(leaf_reason_types(detail))
            elif isinstance(obj,list):
                for q in obj:
                    found.update(leaf_reason_types(q))
            return found

        cuts=[]; decisions=[]
        for region in semantic:
            reason_types=leaf_reason_types(region)
            if reason_types and reason_types.issubset(
                {"low_volume_non_target","discontinuous_activity"}
            ):
                radius=(STD_LOW_VOLUME_BOUNDARY_SEARCH
                        if "low_volume_non_target" in reason_types
                        else STD_CONTINUITY_BOUNDARY_SEARCH)
            elif reason_types and "v070_boundary_refined_v13_veto" in reason_types:
                radius=V070_PREF_BOUNDARY_SEARCH
            elif reason_types and "v9_incremental_preference_veto" in reason_types:
                radius=V9_PREF_BOUNDARY_SEARCH
            else:
                radius=search_radius
            left,right,meta=choose_pair(region["start"],region["end"],radius=radius)
            if (mode=="standard" and reason_types
                and "v070_boundary_refined_v13_veto" in reason_types):
                left=max(float(left),max(
                    0.0,float(region["start"])-V070_PREF_BOUNDARY_OUTSIDE_PAD
                ))
                right=min(float(right),min(
                    float(dur),float(region["end"])+V070_PREF_BOUNDARY_OUTSIDE_PAD
                ))
                meta["boundary_outside_pad_cap"]=V070_PREF_BOUNDARY_OUTSIDE_PAD
                meta["preference_authority"]="V070_REFINED_V13_SHRINK_ONLY_CANDIDATE"
            elif (mode=="standard" and reason_types
                and "v9_incremental_preference_veto" in reason_types):
                left=max(float(left),max(
                    0.0,float(region["start"])-V9_PREF_BOUNDARY_OUTSIDE_PAD
                ))
                right=min(float(right),min(
                    float(dur),float(region["end"])+V9_PREF_BOUNDARY_OUTSIDE_PAD
                ))
                meta["boundary_outside_pad_cap"]=V9_PREF_BOUNDARY_OUTSIDE_PAD
                meta["preference_authority"]="V9_INCREMENTAL_VETO_ONLY_WHEN_V7_KEEP"
            if (mode=="standard" and reason_types
                and reason_types.issubset({"discontinuous_activity"})):
                left=max(float(left),max(
                    0.0,float(region["start"])-STD_CONTINUITY_BOUNDARY_OUTSIDE_PAD
                ))
                right=min(float(right),min(
                    float(dur),float(region["end"])+STD_CONTINUITY_BOUNDARY_OUTSIDE_PAD
                ))
                meta["boundary_outside_pad_cap"]=STD_CONTINUITY_BOUNDARY_OUTSIDE_PAD
            meta["boundary_search_radius"]=radius
            cuts.append([left,right])
            decisions.append({"semantic_start":region["start"],"semantic_end":region["end"],
                              "cut_start":left,"cut_end":right,
                              "reasons":region["reasons"],**meta})
        cuts.sort()
        merged=[]
        for a,b in cuts:
            if not merged or a>merged[-1][1]+1e-6:
                merged.append([a,b])
            else:
                merged[-1][1]=max(merged[-1][1],b)

        # Merge tiny retained islands (<1.5s) into deletion.
        changed=True
        while changed and len(merged)>1:
            changed=False
            out=[]
            i=0
            while i<len(merged):
                if i<len(merged)-1 and merged[i+1][0]-merged[i][1]<MIN_ISLAND:
                    out.append([merged[i][0],merged[i+1][1]])
                    i+=2; changed=True
                else:
                    out.append(merged[i]); i+=1
            merged=out

        keep=[]; cur=0.0
        for a,b in merged:
            if a-cur>=MIN_KEEP: keep.append([cur,a])
            cur=max(cur,b)
        if dur-cur>=MIN_KEEP: keep.append([cur,dur])

        if not keep:
            if mode=="standard":
                reason_types=set()
                for d in decisions:
                    reason_types.update(leaf_reason_types(d.get("reasons",[])))
                rep={
                    "source":str(src),"output":"",
                    "status":"REJECT_QUIET_OR_DISCONTINUOUS",
                    "reject_all_first_pass":True,
                    "reject_reason_types":sorted(reason_types),
                    "source_duration":duration,
                    "output_duration_estimate":0.0,
                    "speech_candidates":len(segs),
                    "target_gap_candidates":extra_semantic or [],
                    "low_volume_candidates":low_volume_regions,
                    "discontinuous_activity_candidates":discontinuous_regions,
                    "cuts":merged,"keep":[],"decisions":decisions,
                    "policy":{
                        "standard_content_policy":"quiet_auditok_refined_discontinuity_dense_speech_v9",
                        "standard_low_volume":True,
                        "standard_low_volume_candidate_median_floor_dbfs":STD_LOW_VOLUME_MEDIAN_DBFS_FLOOR,
                        "standard_low_volume_candidate_median_ceil_dbfs":STD_LOW_VOLUME_MEDIAN_DBFS_CEIL,
                        "standard_low_volume_track_q10_margin_db":STD_LOW_VOLUME_TRACK_Q10_MARGIN_DB,
                        "standard_continuity":True,
                        "standard_continuity_window_s":STD_CONTINUITY_WINDOW,
                        "standard_continuity_step_s":STD_CONTINUITY_STEP,
                        "standard_continuity_max_low_fraction":STD_CONTINUITY_MAX_LOW_FRAC,
                        "standard_continuity_max_low_run_s":STD_CONTINUITY_MAX_LOW_RUN,
                        "standard_continuity_external_verifier":"auditok",
                        "standard_continuity_auditok_validator":AUDITOK_DISCONTINUITY_VALIDATOR,
                        "standard_continuity_auditok_max_silence_s":AUDITOK_DISCONTINUITY_MAX_SILENCE,
                        "standard_continuity_auditok_min_events":AUDITOK_DISCONTINUITY_MIN_EVENTS,
                        "standard_continuity_auditok_context_s":AUDITOK_DISCONTINUITY_CONTEXT,
                        "standard_boundary_refiner_validator":AUDITOK_BOUNDARY_VALIDATOR,
                        "standard_boundary_refiner_max_silence_s":AUDITOK_BOUNDARY_MAX_SILENCE,
                        "standard_boundary_refiner_pre_context_s":AUDITOK_BOUNDARY_PRE_CONTEXT,
                        "standard_boundary_refiner_post_context_s":AUDITOK_BOUNDARY_POST_CONTEXT,
                        "standard_boundary_refiner_interior_min_dur_s":AUDITOK_BOUNDARY_INTERIOR_MIN_DUR,
                        "standard_boundary_refiner_terminal_min_dur_s":AUDITOK_BOUNDARY_TERMINAL_MIN_DUR,
                        "crossfade_s":XFADE,
                    },
                }
                rp=out_dir/f"{artifact_base}_report.json"
                rp.write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding="utf-8")
                self.log(f"First-pass whole-track discard: {src.name} ({','.join(sorted(reason_types))})")
                return rep
            raise RuntimeError("没有可保留的音频区间")

        filt=[]
        for i,(a,b) in enumerate(keep):
            filt.append(f"[0:a]atrim=start={a:.6f}:end={b:.6f},asetpts=PTS-STARTPTS[k{i}]")
        if len(keep)==1:
            filt.append("[k0]anull[out]")
        else:
            prev="k0"
            for i in range(1,len(keep)):
                d=min(XFADE,(keep[i-1][1]-keep[i-1][0])/3,(keep[i][1]-keep[i][0])/3)
                d=max(.08,d); lab=f"x{i}"
                filt.append(f"[{prev}][k{i}]acrossfade=d={d:.6f}:c1=qsin:c2=qsin[{lab}]")
                prev=lab
            filt.append(f"[{prev}]anull[out]")

        stem=src.stem
        use_work_flac=bool(
            mode=="standard" and STANDARD_INTERMEDIATE_FLAC_ENABLED
        )
        out=out_dir/f"{artifact_base}_trimmed{'.flac' if use_work_flac else '.wav'}"
        work_codec=(
            ["-c:a","flac","-compression_level",str(INTERMEDIATE_FLAC_COMPRESSION)]
            if use_work_flac else ["-c:a","pcm_s24le"]
        )
        fp=out_dir/f"{artifact_base}_filter.txt"
        virtual_audio=None
        if virtual_mode:
            if mode!="standard":
                raise ValueError("virtual_mode is currently supported only in standard mode")
            from virtual_timeline import apply_keep_crossfade
            virtual_audio=apply_keep_crossfade(
                audio,keep,SR_ANALYSIS,xfade=XFADE
            )
        else:
            fp.write_text(";\n".join(filt),encoding="utf-8")
            run_hidden(["ffmpeg","-y","-v","error","-i",str(src),
                            "-filter_complex_script",str(fp),"-map","[out]",
                            *work_codec,"-ar",str(sample_rate),"-ac",str(channels),str(out)],
                           check=True)
        rep={
            "source":str(src),"output":("" if virtual_mode else str(out)),
            "source_duration":duration,
            "output_duration_estimate":sum(b-a for a,b in keep)-XFADE*max(0,len(keep)-1),
            "speech_candidates":len(segs),
            "target_gap_candidates":extra_semantic or [],
            "low_volume_candidates":low_volume_regions,
            "discontinuous_activity_candidates":discontinuous_regions,
            "discontinuous_activity_proposals":(
                discontinuous_proposals if mode=="standard" else []
            ),
            "cuts":merged,"keep":keep,"decisions":decisions,
            "virtual_mode":bool(virtual_mode),
            "policy":{
                "short_speech":"keep_when_surrounded_by_content",
                "long_single_s":LONG_SINGLE,
                "dense_span_s":DENSE_SPAN,
                "dense_speech_s":DENSE_SPEECH,
                "dense_ratio":DENSE_RATIO,
                "short_dense":True,
                "short_dense_gap_s":SHORT_DENSE_GAP,
                "short_dense_min_speech_s":SHORT_DENSE_MIN_SPEECH,
                "short_dense_min_ratio":SHORT_DENSE_MIN_RATIO,
                "intermittent_long":True,
                "intermittent_gap_s":INTERMITTENT_GAP,
                "intermittent_min_span_s":INTERMITTENT_MIN_SPAN,
                "intermittent_min_speech_s":INTERMITTENT_MIN_SPEECH,
                "intermittent_min_ratio":INTERMITTENT_MIN_RATIO,
                "long_low_activity":mode=="aggressive",
                "low_activity_min_region_s":LOW_ACTIVITY_MIN_REGION if mode=="aggressive" else None,
                "standard_low_volume":mode=="standard",
                "standard_low_volume_ratio":STD_LOW_VOLUME_RATIO if mode=="standard" else None,
                "standard_low_volume_min_region_s":STD_LOW_VOLUME_MIN_REGION if mode=="standard" else None,
                "standard_low_volume_robust_window_s":STD_LOW_VOLUME_ROBUST_WINDOW if mode=="standard" else None,
                "standard_low_volume_robust_min_quiet_s":STD_LOW_VOLUME_ROBUST_MIN_QUIET if mode=="standard" else None,
                "standard_low_volume_boundary_search_s":STD_LOW_VOLUME_BOUNDARY_SEARCH if mode=="standard" else None,
                "standard_low_volume_candidate_median_floor_dbfs":STD_LOW_VOLUME_MEDIAN_DBFS_FLOOR if mode=="standard" else None,
                "standard_low_volume_candidate_median_ceil_dbfs":STD_LOW_VOLUME_MEDIAN_DBFS_CEIL if mode=="standard" else None,
                "standard_low_volume_track_q10_margin_db":STD_LOW_VOLUME_TRACK_Q10_MARGIN_DB if mode=="standard" else None,
                "standard_low_volume_target_protection":False if mode=="standard" else None,
                "standard_content_policy":"quiet_auditok_refined_discontinuity_dense_speech_v9" if mode=="standard" else None,
                "standard_continuity":mode=="standard",
                "standard_continuity_window_s":STD_CONTINUITY_WINDOW if mode=="standard" else None,
                "standard_continuity_step_s":STD_CONTINUITY_STEP if mode=="standard" else None,
                "standard_continuity_max_low_fraction":STD_CONTINUITY_MAX_LOW_FRAC if mode=="standard" else None,
                "standard_continuity_max_low_run_s":STD_CONTINUITY_MAX_LOW_RUN if mode=="standard" else None,
                "standard_continuity_boundary_search_s":STD_CONTINUITY_BOUNDARY_SEARCH if mode=="standard" else None,
                "standard_continuity_boundary_outside_pad_s":STD_CONTINUITY_BOUNDARY_OUTSIDE_PAD if mode=="standard" else None,
                "standard_continuity_external_verifier":"auditok" if mode=="standard" else None,
                "standard_continuity_auditok_validator":AUDITOK_DISCONTINUITY_VALIDATOR if mode=="standard" else None,
                "standard_continuity_auditok_max_silence_s":AUDITOK_DISCONTINUITY_MAX_SILENCE if mode=="standard" else None,
                "standard_continuity_auditok_min_events":AUDITOK_DISCONTINUITY_MIN_EVENTS if mode=="standard" else None,
                "standard_continuity_auditok_context_s":AUDITOK_DISCONTINUITY_CONTEXT if mode=="standard" else None,
                "standard_boundary_refiner_validator":AUDITOK_BOUNDARY_VALIDATOR if mode=="standard" else None,
                "standard_boundary_refiner_max_silence_s":AUDITOK_BOUNDARY_MAX_SILENCE if mode=="standard" else None,
                "standard_boundary_refiner_pre_context_s":AUDITOK_BOUNDARY_PRE_CONTEXT if mode=="standard" else None,
                "standard_boundary_refiner_post_context_s":AUDITOK_BOUNDARY_POST_CONTEXT if mode=="standard" else None,
                "standard_boundary_refiner_interior_min_dur_s":AUDITOK_BOUNDARY_INTERIOR_MIN_DUR if mode=="standard" else None,
                "standard_boundary_refiner_terminal_min_dur_s":AUDITOK_BOUNDARY_TERMINAL_MIN_DUR if mode=="standard" else None,
                "aggressive_quiet":mode=="aggressive",
                "aggressive_quiet_window_s":AGGR_QUIET_WINDOW if mode=="aggressive" else None,
                "aggressive_quiet_min_region_s":AGGR_QUIET_MIN_REGION if mode=="aggressive" else None,
                "speech_plus_quiet":mode=="aggressive",
                "tail_rule":mode=="aggressive",
                "crossfade_s":XFADE
            }
        }
        rp=out_dir/f"{artifact_base}_report.json"
        rp.write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding="utf-8")
        removed=sum(b-a for a,b in merged)
        if virtual_mode:
            rep["_virtual_audio"]=virtual_audio
            rep["_virtual_stages"]=[{
                "kind":"first_pass","cuts":merged,"keep":keep,
            }]
        self.log(f"完成: {src.name} -> {out.name}  删除约 {removed:.1f}s")
        return rep

GENERATED_INPUT_DIR_PREFIXES=(
    "_ASMR_local_trial_",
    "_FINAL_PRODUCTS",
    "_manual_review",
    "_sandbox",
    "_formal_",
    "_residual_",
    "_near_threshold",
    "_dual_vocal",
    "_pre_",
    "_previous_",
    "_rejected_",
    "_superseded_",
    "_interrupted_",
)

def _is_generated_folder_input(path:Path,scan_root:Path):
    """Exclude our own derived/review trees during recursive folder scans.

    Explicitly selecting one audio file is still allowed; this guard only
    prevents a broad media-root scan from recursively
    ingesting products and review clips as if they were new source material.
    """
    try:
        rel=path.relative_to(scan_root)
    except ValueError:
        return False
    for part in rel.parts[:-1]:
        if part.casefold() in ("_asmr_processed","_asmr_selected"):
            return True
        if any(part.casefold().startswith(prefix.casefold()) for prefix in GENERATED_INPUT_DIR_PREFIXES):
            return True
    return False

def collect_inputs(paths: Iterable[str]):
    files=[]
    # The launcher/engine passes the actual destination via this same override.
    # Exclude a nested output tree, not its unrelated siblings or all sources
    # when the user deliberately chooses the input root as the output root.
    override=os.environ.get("ASMR_OUTPUT_ROOT", "").strip()
    output_base=Path(override).expanduser().resolve() if override else None
    for raw in paths:
        p=Path(raw).expanduser().resolve()
        if p.is_file() and p.suffix.lower() in SUPPORTED:
            files.append((p,p.parent))
        elif p.is_dir():
            nested_output=(output_base if output_base is not None
                           and output_base!=p and output_base.is_relative_to(p)
                           else None)
            for f in p.rglob("*"):
                if not f.is_file() or f.suffix.lower() not in SUPPORTED:
                    continue
                if _is_generated_folder_input(f,p):
                    continue
                if nested_output is not None and (f.is_relative_to(nested_output)
                        or f.resolve().is_relative_to(nested_output)):
                    continue
                # Legacy products may live beside sources instead of under an
                # _ASMR_processed directory.  Do not recursively re-ingest
                # those as source audio, while still allowing explicit
                # single-file selection above.
                _stem=f.stem.lower()
                if (_stem.endswith("_trimmed")
                        or _stem.endswith("_aggressive_trimmed")
                        or _stem.endswith("_nextgen")
                        or _stem.endswith("_nextgen_merged")):
                    continue
                files.append((f,p))
    # de-dup
    seen=set(); out=[]
    for f,root in files:
        k=str(f).lower()
        if k not in seen:
            seen.add(k); out.append((f,root))
    return out

def output_dir_for(src: Path, root: Path):
    override=os.environ.get("ASMR_OUTPUT_ROOT","").strip()
    if override:
        base=Path(override).expanduser().resolve()
        if root.is_dir() and src.is_relative_to(root):
            rel=src.parent.relative_to(root)
            return base/rel
        return base
    if root.is_dir() and src.is_relative_to(root):
        rel=src.parent.relative_to(root)
        return root/"_ASMR_processed"/rel
    return src.parent/"_ASMR_processed"

def _freeze_first_seen_inputs(pairs,mode="standard",outdir_for=None):
    """Snapshot never-before-reported sources before any processing begins."""
    outdir_for=outdir_for or output_dir_for
    mode=str(mode).strip().lower()
    first_seen=set()
    frozen={}
    for src,root in pairs:
        src=Path(src).resolve()
        root=Path(root)
        out=outdir_for(src,root)
        if mode=="standard":
            artifact=src.stem
        elif mode=="aggressive":
            artifact=f"{src.stem}_aggressive"
        else:
            artifact=f"{src.stem}_nextgen"
        # A source may previously have been processed by selecting its local
        # album/subfolder, while today the user scans a higher root such as
        # a broad media root. Check both canonical layouts so changing scan root does
        # not falsely turn an old source into a "first-seen" item.
        reports=[
            src.parent/"_ASMR_processed"/f"{artifact}_report.json",
            out/f"{artifact}_report.json",
        ]
        if any(r.exists() for r in reports):
            continue
        key=str(src)
        first_seen.add(key)
        try:
            sig=_edge_sha256(src)
        except Exception:
            sig=""
        frozen[key]={
            "source":key,
            "edge_sha256":sig,
            "size_bytes":src.stat().st_size,
            "mode":mode,
            "human_truth":"PENDING",
            "calibration_use":"FORBIDDEN_UNTIL_HUMAN_REVIEW",
        }
    return first_seen,frozen


def _direct_ear_rescue_hits(target):
    hits=0
    for row in target.get("windows",[]) or []:
        ear=float(row.get("scores",{}).get(
            "ear licking ASMR close to the microphone",0.0
        ))
        ref=row.get("reference_margin")
        speech=float(row.get("speech_score",1.0))
        if (ear>=SED_RESCUE_DIRECT_EAR_MIN and ref is not None
            and float(ref)>=SED_RESCUE_DIRECT_REF_MIN
            and speech<=SED_RESCUE_DIRECT_SPEECH_MAX):
            hits+=1
    return hits


def apply_secondary_asmr_sed_rescue(pairs, clap_targets, log=print):
    """One-way rescue for CLAP rejects with ear-specific + SED evidence."""
    sed_candidates=[]
    for src,_ in pairs:
        key=str(src.resolve())
        target=clap_targets.get(key)
        if not target or target.get("accepted",False):
            continue
        direct_hits=_direct_ear_rescue_hits(target)
        target["direct_ear_rescue_hits"]=direct_hits
        if (int(target.get("reference_hits_ge_0_05",0))>=SED_RESCUE_REF_HITS_005 and
            int(target.get("reference_hits_ge_0_10",0))>=SED_RESCUE_REF_HITS_010 and
            direct_hits>=SED_RESCUE_DIRECT_HITS):
            sed_candidates.append(src)
    if not sed_candidates:
        return {}

    from asmr_sed_gate_bridge import evaluate_support_batch
    sed_secondary=evaluate_support_batch(sed_candidates,log)
    for src in sed_candidates:
        key=str(src.resolve())
        target=clap_targets.get(key)
        support=sed_secondary.get(key)
        if not target or not support:
            continue
        target["secondary_asmr_sed"]=support
        if support.get("support",False):
            old_decision=target.get("decision","")
            old_reason=target.get("reason","")
            target["rescued_from_decision"]=old_decision
            target["rescued_from_reason"]=old_reason
            target["accepted"]=True
            target["decision"]="ACCEPT_TARGET_CONTENT"
            target["reason"]="asmr_sed_secondary_rescue"
            target["engine"]=target.get("engine","clap")+"+asmr_sed_rescue_v1"
            log(
                f"目标内容 gate: ASMR-SED 二级救回 {src.name} "
                f"(mouth_windows={support.get('mouth_hits_ge_0_10',0)})"
            )
    return sed_secondary

def apply_short_gap_sed_confirmation(pairs, clap_targets, clap_gaps, log=print):
    """Promote short CLAP gap candidates only when ASMR-SED sees no Mouth.

    This replaces the old standard-mode low-activity/VAD deletion with a
    stronger two-model agreement: CLAP says no substantive ear-lick target and
    frame-level ASMR-SED says Mouth_Sounds are essentially absent.
    """
    pending=[]
    with tempfile.TemporaryDirectory(prefix="asmr_short_gap_sed_") as td:
        td=Path(td)
        for fi,(src,_) in enumerate(pairs):
            key=str(src.resolve())
            target=clap_targets.get(key,{})
            audit=clap_gaps.get(key,{})
            if mode=="aggressive" and not target.get("accepted",False):
                continue
            for ci,c in enumerate(audit.get("short_candidates",[]) or []):
                a=max(0.0,float(c.get("start",0.0)))
                b=max(a,float(c.get("end",a)))
                if b-a<1.0:
                    continue
                clip=td/f"f{fi:03d}_c{ci:03d}.wav"
                run_hidden([
                    "ffmpeg","-y","-v","error","-ss",f"{a:.3f}",
                    "-t",f"{b-a:.3f}","-i",str(src),
                    "-ac","1","-ar",str(SR_ANALYSIS),
                    "-c:a","pcm_s16le",str(clip)
                ],check=True)
                pending.append((key,c,clip))
        if not pending:
            return

        from asmr_sed_gate_bridge import evaluate_support_batch
        sed=evaluate_support_batch([x[2] for x in pending],log)
        by_file={}
        for key,c,clip in pending:
            ev=sed.get(str(clip.resolve()),{}) or {}
            hits05=int(ev.get("mouth_hits_ge_0_05",0))
            fracmax=float(ev.get("mouth_fraction_max",0.0))
            top3=float(ev.get("mouth_mean_top3",0.0))
            no_mouth=(
                hits05==0
                and fracmax<SHORT_GAP_SED_MOUTH_FRAC_MAX
                and top3<SHORT_GAP_SED_MOUTH_TOP3_MAX
            )
            check={
                "candidate":c,
                "decision":"CONFIRM_DELETE" if no_mouth else "PROTECT_MOUTH",
                "mouth_hits_ge_0_05":hits05,
                "mouth_fraction_max":fracmax,
                "mouth_mean_top3":top3,
                "thresholds":{
                    "mouth_hits_ge_0_05":0,
                    "mouth_fraction_max_lt":SHORT_GAP_SED_MOUTH_FRAC_MAX,
                    "mouth_mean_top3_lt":SHORT_GAP_SED_MOUTH_TOP3_MAX,
                },
            }
            by_file.setdefault(key,[]).append(check)
            if no_mouth:
                promoted={
                    "start":float(c["start"]),
                    "end":float(c["end"]),
                    "type":"short_no_target_clap_sed_confirmed",
                    "detail":{
                        **dict(c.get("detail",{})),
                        "sed_confirmation":{
                            "mouth_hits_ge_0_05":hits05,
                            "mouth_fraction_max":fracmax,
                            "mouth_mean_top3":top3,
                        },
                    },
                }
                clap_gaps[key].setdefault("cuts",[]).append(promoted)
        for key,checks in by_file.items():
            audit=clap_gaps[key]
            audit["short_candidate_checks"]=checks
            audit["cuts"]=sorted(
                audit.get("cuts",[]),key=lambda x:float(x.get("start",0.0))
            )
            confirmed=sum(x["decision"]=="CONFIRM_DELETE" for x in checks)
            if confirmed:
                log(f"轨内短无目标区间: SED 确认 {confirmed}/{len(checks)} 个候选可删")


def batch(
    paths, log=print, mode="standard", output_format="flac",
    nextgen_precise=False,
    explicit_output_dirs=None, summary_directory=None,
):
    log=make_unicode_safe_log(log)
    mode=str(mode).strip().lower()
    if mode not in ("standard","aggressive","nextgen"):
        raise ValueError(f"未知处理模式: {mode}")
    pairs=collect_inputs(paths)
    # Optional routing is supplied only by explicit multi-file selection.
    # Normal single-file and recursive folder behavior remain unchanged.
    def destination(src,root):
        key=str(Path(src).resolve()).casefold()
        if explicit_output_dirs and key in explicit_output_dirs:
            return Path(explicit_output_dirs[key])
        return output_dir_for(src,root)
    if not pairs:
        raise RuntimeError("没有找到支持的音频文件")

    if mode=="nextgen":
        from concurrent.futures import ThreadPoolExecutor
        from nextgen_product import run as run_nextgen_product
        from nextgen_selector import get_selector as get_nextgen_selector
        fmt=str(output_format or "flac").strip().lower()
        if fmt not in ("flac","wav","m4a","mp3"):
            raise ValueError(f"未知输出格式: {fmt}")
        ok=rejected=fail=0
        rows=[]
        pipeline_enabled=(
            len(pairs)>1
            and os.environ.get("ASMR_NEXTGEN_BATCH_PIPELINE","1").strip().lower()
                not in ("0","false","off","no")
        )
        selector=get_nextgen_selector()
        precise_runtime_enabled=False
        precise_pack_status=None
        if nextgen_precise:
            from nextgen_atst_shadow import precise_model_pack_status
            precise_pack_status=precise_model_pack_status()
            precise_runtime_enabled=bool(precise_pack_status.get("ready"))
            if precise_runtime_enabled:
                log(
                    "NextGen 精确强化: guarded FULL_DELETE 守门已启用；"
                    "PARTIAL 仍仅 shadow，不会应用。"
                )
            else:
                installer=precise_pack_status.get("installer") or (
                    Path(__file__).resolve().parent /
                    "install_precise_model_pack.ps1"
                )
                log(
                    "NextGen 精确强化模型包未就绪，本次安全回退到默认 "
                    "NextGen KEEP，不会偷偷下载大模型。"
                )
                log(f"如需启用，请主动运行: {installer}")
        log(
            "NextGen 连续好段模式: M2D 偏好特征 -> 双头时序评分 -> "
            "全局 DP -> 原源文件单次渲染"
        )
        if pipeline_enabled:
            log("NextGen 批处理流水线: 当前文件渲染时预规划下一文件（单后台 planner）")

        def plan_one(src):
            t0=time.perf_counter()
            try:
                return {
                    "plan":selector.plan_source(
                        src,
                        guarded_full_delete_candidate=bool(
                            precise_runtime_enabled
                        ),
                    ),
                    "decision_wall_s":time.perf_counter()-t0,
                    "error":None,
                    "traceback":"",
                }
            except Exception as exc:
                return {
                    "plan":None,
                    "decision_wall_s":time.perf_counter()-t0,
                    "error":exc,
                    "traceback":traceback.format_exc(),
                }

        def render_one(src,root,current_plan):
            if current_plan.get("error") is not None:
                raise current_plan["error"]
            out_dir=destination(src,root)
            return run_nextgen_product(
                src,out_dir,output_format=fmt,xfade_s=.08,plan_only=False,
                precomputed_plan=current_plan.get("plan"),
                precomputed_decision_wall_s=current_plan.get("decision_wall_s"),
            )

        def consume(src,current_plan,finish_result):
            nonlocal ok,rejected,fail
            try:
                result=finish_result()
                plan=result.get("plan") or {}
                render=result.get("render")
                if not plan.get("keep") or not render:
                    rejected+=1
                    rows.append({
                        "source":str(src),"output":"","status":"REJECT_NO_KEEP",
                        "mode":"nextgen","output_format":fmt,
                    })
                    log(f"NextGen 无可保留连续好段: {src.name}")
                else:
                    ok+=1
                    rows.append({
                        "source":str(src),"output":str(render.get("output") or ""),
                        "status":"OK","mode":"nextgen","output_format":fmt,
                        "keep_segments":len(plan.get("keep") or []),
                        "keep_ratio":float(plan.get("keep_ratio",0.0)),
                        "decision_wall_s":float(result.get("decision_wall_s",0.0)),
                        "render_s":float(render.get("render_s",0.0)),
                        "nextgen_precise":bool(nextgen_precise),
                        "nextgen_precise_active":bool(
                            precise_runtime_enabled
                        ),
                        "guarded_full_delete_removed_s":float(
                            (plan.get("guarded_full_delete_candidate") or {}).get(
                                "removed_s",0.0
                            ) or 0.0
                        ),
                    })
                    log(
                        f"NextGen 完成: {src.name} | "
                        f"KEEP {len(plan.get('keep') or [])} 段 / "
                        f"{float(plan.get('keep_ratio',0.0))*100:.1f}% | "
                        f"决策 {float(result.get('decision_wall_s',0.0)):.1f}s + "
                        f"渲染 {float(render.get('render_s',0.0)):.1f}s"
                    )
            except Exception as e:
                fail+=1
                rows.append({
                    "source":str(src),"output":"","status":"ERROR",
                    "mode":"nextgen","output_format":fmt,"error":str(e),
                })
                log(f"NextGen 失败: {src.name}: {e}")
                if current_plan.get("traceback"):
                    log(current_plan["traceback"])
                else:
                    log(traceback.format_exc())

        two_export_workers=(
            pipeline_enabled
            and os.environ.get("ASMR_NEXTGEN_RENDER_WORKERS","1").strip()=="2"
        )
        if two_export_workers:
            # Source names may share a stem across formats. Only distinct
            # output/report targets may publish independently.
            try:
                target_keys=[
                    os.path.normcase(str((destination(src,root)/
                        f"{src.stem}_nextgen_report.json").resolve()))
                    for src,root in pairs
                ]
                two_export_workers=len(set(target_keys))==len(target_keys)
            except (OSError, RuntimeError):
                two_export_workers=False
        if two_export_workers:
            pending=[]
            with ThreadPoolExecutor(max_workers=2) as exports_pool:
                for src,root in pairs:
                    current=plan_one(src)
                    # One planner, two in-flight renders; observe input order
                    # even when file sizes and completion times differ.
                    if len(pending)==2:
                        prev,state,future=pending.pop(0)
                        consume(prev,state,future.result)
                    pending.append((src,current,exports_pool.submit(render_one,src,root,current)))
                for prev,state,future in pending:
                    consume(prev,state,future.result)
        else:
            current_plan=plan_one(pairs[0][0])
            with ThreadPoolExecutor(max_workers=1) as planner_pool:
                for idx,(src,root) in enumerate(pairs):
                    # Only overlap when this file will actually render.  A 0-KEEP
                    # item has no useful work to hide the next planning pass behind.
                    current_keep=(current_plan.get("plan") or {}).get("keep") or []
                    next_future=None
                    if pipeline_enabled and current_keep and idx+1<len(pairs):
                        next_future=planner_pool.submit(plan_one,pairs[idx+1][0])

                    consume(src,current_plan,lambda:render_one(src,root,current_plan))

                    if idx+1<len(pairs):
                        # If current had no render, start the next plan now rather
                        # than creating pointless planner/render contention.
                        current_plan=(
                            next_future.result()
                            if next_future is not None
                            else plan_one(pairs[idx+1][0])
                        )

        base=Path(summary_directory) if summary_directory is not None else destination(pairs[0][0],pairs[0][1])
        base.mkdir(parents=True,exist_ok=True)
        summary=base/"batch_summary_nextgen.csv"
        existing_rows=[]
        if summary.exists():
            try:
                with summary.open("r",newline="",encoding="utf-8-sig") as f:
                    existing_rows=list(csv.DictReader(f))
            except Exception as e:
                log(f"读取已有 NextGen batch_summary 失败，改为仅写本轮结果: {type(e).__name__}: {e}")
        summary_rows=merge_summary_rows(existing_rows,rows)
        cols=sorted({k for r in summary_rows for k in r})
        with summary.open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(summary_rows)
        return ok,rejected,fail

    # Human blind-validation collection is disabled by default.  The current
    # production workflow is machine-only; development builds may opt in
    # explicitly with ASMR_ENABLE_BLIND_VALIDATION=1.
    _blind_enabled=os.environ.get("ASMR_ENABLE_BLIND_VALIDATION","").strip()=="1"
    if _blind_enabled:
        first_seen_sources,first_seen_frozen=_freeze_first_seen_inputs(pairs,mode,destination)
    else:
        first_seen_sources,first_seen_frozen=set(),{}

    # Persist honest blind candidates only in an explicitly opted-in
    # development run.  Public/machine-only production never depends on it.
    blind_registry_path=None
    _asmr_root=Path(os.environ.get("ASMR_LIBRARY_ROOT",str(Path.home()))).expanduser().resolve()
    _managed_blind={
        key:meta for key,meta in first_seen_frozen.items()
        if Path(key).resolve().is_relative_to(_asmr_root)
    }
    if _managed_blind:
        try:
            from blind_validation_registry import freeze_sources
            blind_registry_path=freeze_sources(_managed_blind,_asmr_root)
        except (ModuleNotFoundError, ImportError):
            # Public/machine-only builds intentionally omit the development
            # blind-review registry.  It must never block inference.
            blind_registry_path=None
    proc=None
    log("处理模式: " + ("激进净化（尽量删除所有可靠真实说话）" if mode=="aggressive" else "标准 v3/v4（目标二审 + 安静/不连续/密集语言 + 双模型人声边界）"))
    if first_seen_sources:
        log(
            f"首次处理音频: {len(first_seen_sources)} 条；已在处理前冻结为盲测候选，"
            "人工裁决前禁止用于调参。"
        )
        if blind_registry_path is not None:
            log(f"盲测持久 registry: {blind_registry_path}；人工 KEEP 前中央成品发布 HOLD。")
    else:
        if _blind_enabled:
            log("首次处理音频: 0 条；本轮全部为已有 report/source，不计作盲测。")
        else:
            log("人工盲测采样: 已关闭（机器-only 生产模式）")
    gate=None
    clap_targets={}
    clap_gaps={}

    if mode=="standard":
        # Standard policy: only sustained quiet, Auditok-confirmed local
        # discontinuity, and dense real speech have deletion authority.
        # CLAP / semantic target-gap are aggressive-only.
        for src,_ in pairs:
            key=str(src.resolve())
            clap_targets[key]={
                "engine":"standard_content_agnostic_auditok_v9",
                "accepted":True,
                "decision":"BYPASS_CONTENT_GATE",
                "reason":"quiet_auditok_refined_discontinuity_dense_speech",
                "max_score":0.0,"mean_score":0.0,"median_score":0.0,
                "speech_mean":0.0,"target_hits_ge_0_5":0,
                "reference_margin_median":0.0,
                "reference_hits_ge_0_05":0,"reference_hits_ge_0_10":0,
                "specific_hits_ge_0_05":0,"specific_hits_ge_0_10":0,
                "hard_negative_margin_median":0.0,
            }
            clap_gaps[key]={
                "engine":"standard_content_agnostic_auditok_v9",
                "status":"DISABLED",
                "reason":"standard_has_no_semantic_target_gap_pruning",
                "cuts":[],"strong_windows":[],
            }
        log("标准模式: 持续安静 + Auditok确认不连续 + 密集真实人声；前置 CLAP gate / target-gap 停用，最终成品仅做保守整轨目标二审")
    else:
        from target_content_gate import TargetContentGate
        gate=TargetContentGate(log)
        try:
            from clap_target_gate_bridge import evaluate_gate_and_gap_batch
            clap_targets,clap_gaps=evaluate_gate_and_gap_batch(
                [src for src,_ in pairs],log,aggressive=True
            )
            log("目标内容 gate + 轨内 gap: CLAP CUDA 单 worker 已就绪")
        except Exception as e:
            log(f"目标内容 gate: CLAP 不可用，回退 AST ({type(e).__name__}: {e})")

    # One-way secondary rescue for CLAP hard-negative false rejects.  Do not run
    # the ASMR-specific SED on easy files: only rejected tracks that already
    # have substantial positive-reference evidence are ambiguous enough to
    # justify a second model.  The SED cannot turn an accepted CLAP result into
    # a reject.
    sed_secondary={}
    if mode=="aggressive":
        try:
            sed_secondary=apply_secondary_asmr_sed_rescue(pairs,clap_targets,log)
        except Exception as e:
            log(f'二级目标确认: ASMR-SED 不可用，保持原 CLAP 判定 ({type(e).__name__}: {e})')

    # A track rescued specifically because CLAP's hard-negative logic was too
    # strict must not immediately be subjected to CLAP-only long-gap deletion.
    # The ordinary accepted tracks already received their gap scan in the same
    # CLAP worker as the file-level gate, with one source decode.
    rescued_tracks=[
        src for src,_ in pairs
        if clap_targets.get(str(src.resolve()),{}).get("reason","")
           =="asmr_sed_secondary_rescue"
    ]
    for src in rescued_tracks:
        clap_gaps[str(src.resolve())]={
            "engine":"asmr_sed_rescue_gap_protection_v1",
            "status":"SKIPPED_SECONDARY_RESCUE",
            "reason":"preserve_rescued_track_from_clap_only_gap_pruning",
            "cuts":[],
        }

    # Standard mode has no semantic target-gap deletion at all.
    if clap_gaps and mode=="aggressive":
        log('轨内目标区间 audit: 激进 reference gap 已在主 CLAP worker 完成（45s）')
    # Load Whisper lazily only after a file passes the file-level target gate.
    # Rejected whole tracks should not pay the ASR model-load cost.
    auditor=None
    rows=[]; ok=0; fail=0; rejected=0
    post_clean_pending=[]

    # V10 preserves the promoted V9 destructive veto unchanged and adds only
    # non-destructive high-confidence keep support for V7-low windows.
    # Rescue windows never become interval-cut authority here.
    preference_v9={}  # compatibility variable; values use the V10 policy schema
    if mode=="standard":
        try:
            from v13_second_family_dualphase_bridge import (
                evaluate_batch_cached as evaluate_preference_v10_batch_cached,
            )
            preference_v9=evaluate_preference_v10_batch_cached(
                [src for src,_ in pairs],log
            )
            total_veto=sum(
                int((x or {}).get("veto_window_count",0) or 0)
                for x in preference_v9.values()
            )
            total_cuts=sum(
                len((x or {}).get("cuts",[]) or [])
                for x in preference_v9.values()
            )
            total_rescue=sum(
                int((x or {}).get("rescue_window_count",0) or 0)
                for x in preference_v9.values()
            )
            log(
                f"V10 preference policy: {total_veto} V9 veto window(s), "
                f"{total_cuts} merged cut region(s), {total_rescue} rescue support window(s)"
            )
        except Exception as e:
            preference_v9={}
            log(
                "V10 preference policy unavailable; fail-open with existing "
                f"standard pipeline ({type(e).__name__}: {e})"
            )
    log(f"共找到 {len(pairs)} 个音频。")
    for i,(src,root) in enumerate(pairs,1):
        log(f"[{i}/{len(pairs)}] {src}")
        try:
            out_dir=destination(src,root)
            out_dir.mkdir(parents=True,exist_ok=True)
            artifact_base=src.stem if mode=="standard" else f"{src.stem}_aggressive"

            target=clap_targets.get(str(src.resolve()))
            if target is None:
                if gate is None:
                    raise RuntimeError("标准模式内容无关 gate 状态缺失")
                target=gate.evaluate(src)
                target.setdefault("engine","ast_audioset_fallback")
            target_path=out_dir/f"{src.stem}_target_gate.json"
            target_path.write_text(json.dumps(target,ensure_ascii=False,indent=2),encoding="utf-8")
            log(f"目标 gate [{target.get('engine','unknown')}]: {src.name} -> {target['decision']} "
                f"(max={target.get('max_score',0):.4f}, mean={target.get('mean_score',0):.4f})")

            if mode=="aggressive" and not target.get("accepted",False):
                # Preserve any stale product from an older pipeline, but remove it
                # from the canonical output location so it cannot be mistaken as valid.
                archive=out_dir/"_rejected_previous"
                moved=[]
                candidates=[
                    out_dir/f"{artifact_base}_trimmed.wav",
                    out_dir/f"{artifact_base}_trimmed.flac",
                    out_dir/f"{artifact_base}_report.json",
                    out_dir/f"{artifact_base}_filter.txt",
                    out_dir/f"{artifact_base}_target_gap.json",
                ]
                candidates += list(out_dir.glob(f"{artifact_base}_trimmed.*.txt"))
                candidates += list(out_dir.glob(f"{artifact_base}_trimmed.*.wav"))
                candidates += list(out_dir.glob(f"{artifact_base}_trimmed.*.flac"))
                seen=set()
                for oldp in candidates:
                    if not oldp.exists() or oldp in seen: continue
                    seen.add(oldp)
                    archive.mkdir(parents=True,exist_ok=True)
                    dest=archive/oldp.name
                    if dest.exists():
                        n=1
                        while (archive/f"{oldp.stem}.previous{n}{oldp.suffix}").exists():
                            n+=1
                        dest=archive/f"{oldp.stem}.previous{n}{oldp.suffix}"
                    oldp.replace(dest)
                    moved.append(str(dest))
                rows.append({
                    "source":str(src),"output":"",
                    "status":"REJECT_NO_TARGET_CONTENT",
                    "target_gate_engine":target.get("engine","unknown"),
                    "target_gate_max":round(float(target.get("max_score",0)),6),
                    "target_gate_mean":round(float(target.get("mean_score",0)),6),
                    "target_gate_median":round(float(target.get("median_score",0)),6),
                    "target_gate_speech_mean":round(float(target.get("speech_mean",0)),6),
                    "target_gate_hits":int(target.get("target_hits_ge_0_5",0)),
                    "reference_margin_median":round(float(target.get("reference_margin_median",0)),6),
                    "reference_hits_ge_0_05":int(target.get("reference_hits_ge_0_05",0)),
                    "reference_hits_ge_0_10":int(target.get("reference_hits_ge_0_10",0)),
                    "specific_hits_ge_0_05":int(target.get("specific_hits_ge_0_05",0)),
                    "specific_hits_ge_0_10":int(target.get("specific_hits_ge_0_10",0)),
                    "hard_negative_margin_median":round(float(target.get("hard_negative_margin_median",0)),6),
                    "target_gate_reason":target.get("reason",""),
                    "asmr_sed_rescue":bool(target.get("secondary_asmr_sed",{}).get("support",False)),
                    "asmr_sed_mouth_hits_ge_0_10":int(target.get("secondary_asmr_sed",{}).get("mouth_hits_ge_0_10",0)),
                    "asmr_sed_mouth_fraction_max":round(float(target.get("secondary_asmr_sed",{}).get("mouth_fraction_max",0)),6),
                    "archived_previous":"; ".join(moved)
                })
                rejected+=1
                log(f"跳过: {src.name} —— 没有足够舔耳特异证据（普通湿口腔/吸吮声不能单独放行）")
                continue

            if mode=="standard":
                reused=_try_reuse_completed_standard(src,out_dir,artifact_base,log)
                if reused is not None:
                    rows.append(reused)
                    if reused.get("status")=="OK":
                        ok+=1
                    else:
                        rejected+=1
                    continue

            if proc is None:
                proc=Processor(log)
            if auditor is None:
                from asmr_post_audit import PostAuditor
                auditor=PostAuditor(log)

            gap_audit=clap_gaps.get(str(src.resolve()),{
                "engine":"clap_reference_gap_v2",
                "status":"SKIPPED",
                "cuts":[],
            })
            gap_path=out_dir/f"{artifact_base}_target_gap.json"
            gap_path.write_text(json.dumps(gap_audit,ensure_ascii=False,indent=2),encoding="utf-8")
            gap_cuts=(gap_audit.get("cuts",[]) or []) if mode=="aggressive" else []

            pref_v9=preference_v9.get(str(src.resolve()),{}) if mode=="standard" else {}
            _v070_apply=(
                mode=="standard"
                and os.environ.get("ASMR_V070_BOUNDARY_APPLY","1").strip().lower()
                    in ("1","true","yes","on")
            )
            if isinstance(pref_v9,dict) and _v070_apply and "v070_boundary_candidate_cuts" in pref_v9:
                pref_v9_cuts=pref_v9["v070_boundary_candidate_cuts"]
            else:
                pref_v9_cuts=(
                    pref_v9["v12_proposed_preference_veto_cuts"]
                    if isinstance(pref_v9,dict) and "v12_proposed_preference_veto_cuts" in pref_v9
                    else ((pref_v9.get("cuts",[]) or []) if isinstance(pref_v9,dict) else [])
                )
            pref_v9_path=out_dir/f"{artifact_base}_preference_v10.json"
            if mode=="standard":
                pref_v9_path.write_text(
                    json.dumps(
                        pref_v9 if pref_v9 else {
                            "schema":"user_preference_v10_v9_veto_plus_machine_rescue_worker_v1",
                            "source":str(src.resolve()),
                            "status":"UNAVAILABLE_FAIL_OPEN",
                            "cuts":[],
                        },
                        ensure_ascii=False,indent=2,
                    ),
                    encoding="utf-8",
                )
                if pref_v9_cuts:
                    log(
                        f"V10 preference policy V9 veto: {src.name} -> "
                        f"{len(pref_v9_cuts)} merged region(s)"
                    )
            if gap_cuts:
                pretty=", ".join(
                    f"{float(x['start'])/60:.2f}-{float(x['end'])/60:.2f}min"
                    for x in gap_cuts
                )
                log(f"轨内无实质目标长段: {src.name}: {pretty}")
            semantic_cuts=list(gap_cuts)
            if mode=="standard":
                semantic_cuts.extend(pref_v9_cuts)
            rep=proc.process(
                src,out_dir,
                extra_semantic=semantic_cuts,
                artifact_base=artifact_base,
                mode=mode,
                protected_target_windows=(gap_audit.get("strong_windows",[]) or [])
                    if mode=="aggressive" else [],
            )
            if mode=="standard" and rep.get("reject_all_first_pass",False):
                archived=[]
                for stale in (
                    out_dir/f"{artifact_base}_trimmed.flac",
                    out_dir/f"{artifact_base}_trimmed.wav",
                ):
                    if not stale.exists():
                        continue
                    archive=out_dir/"_rejected_previous"
                    archive.mkdir(parents=True,exist_ok=True)
                    dst=archive/(stale.stem+"_quiet_or_discontinuous_previous"+stale.suffix)
                    n=1
                    while dst.exists():
                        dst=archive/(stale.stem+f"_quiet_or_discontinuous_previous{n}"+stale.suffix)
                        n+=1
                    stale.replace(dst)
                    archived.append(str(dst))

                rp=out_dir/f"{artifact_base}_report.json"
                if rp.exists():
                    rd=json.loads(rp.read_text(encoding="utf-8"))
                    rd["mode"]=mode
                    rd["status"]="REJECT_QUIET_OR_DISCONTINUOUS"
                    rd["resume_identity"]=_standard_resume_identity(src)
                    rd["target_content_gate"]=target
                    rd["target_gap_audit"]=gap_audit
                    rd["preference_v10_policy"]=pref_v9
                    rd["archived_previous"]=archived
                    rp.write_text(json.dumps(rd,ensure_ascii=False,indent=2),encoding="utf-8")

                first_removed=sum(b-a for a,b in rep.get("cuts",[]))
                rows.append({
                    "source":str(src),"output":"",
                    "status":"REJECT_QUIET_OR_DISCONTINUOUS",
                    "mode":mode,
                    "target_gate_engine":target.get("engine","unknown"),
                    "target_gate_reason":target.get("reason",""),
                    "reject_reason_types":";".join(rep.get("reject_reason_types",[])),
                    "low_volume_count":len(rep.get("low_volume_candidates",[])),
                    "low_volume_candidate_s":round(sum(
                        float(x["end"])-float(x["start"])
                        for x in rep.get("low_volume_candidates",[])
                    ),3),
                    "discontinuous_count":len(rep.get("discontinuous_activity_candidates",[])),
                    "discontinuous_candidate_s":round(sum(
                        float(x["end"])-float(x["start"])
                        for x in rep.get("discontinuous_activity_candidates",[])
                    ),3),
                    "first_pass_removed_s":round(first_removed,3),
                    "post_audit_removed_s":0.0,
                    "removed_s":round(first_removed,3),
                    "archived_previous":"; ".join(archived),
                })
                rejected+=1
                log(f"Whole-track quiet/discontinuous discard: {src.name}")
                continue

            if mode=="standard":
                post=auditor.audit_fast_standard_converge(
                    Path(rep["output"]),max_rounds=6
                )
                join_conv={
                    "converged":bool(post.get("converged",False)),
                    "removed_seconds":float(post.get("join_removed_seconds",0.0)),
                    "rounds":[],
                    "covered_by":"standard_fast_full_track_convergence",
                }
            else:
                post=auditor.audit_aggressive_converge(
                    Path(rep["output"]),max_rounds=3
                )
                join_conv={
                    "converged":bool(post.get("converged",False)),
                    "removed_seconds":0.0,
                    "rounds":[],
                    "covered_by":"aggressive_full_track_convergence",
                }

            if not post.get("converged",False):
                rp_incomplete=out_dir/f"{artifact_base}_report.json"
                if rp_incomplete.exists():
                    rd_incomplete=json.loads(rp_incomplete.read_text(encoding="utf-8"))
                    rd_incomplete["mode"]=mode
                    rd_incomplete["post_audit_incomplete"]={
                        "converged":False,
                        "engine":post.get("engine"),
                        "verification_scope":post.get("verification_scope"),
                        "speech_removed_seconds":float(post.get("speech_removed_seconds",0.0)),
                        "join_removed_seconds":float(post.get("join_removed_seconds",0.0)),
                        "removed_seconds":float(post.get("removed_seconds",0.0)),
                        "extra_fulltrack_triggered":bool(post.get("extra_fulltrack_triggered",False)),
                        "extra_fulltrack_passes":int(post.get("extra_fulltrack_passes",0)),
                        "extra_fulltrack_pass_budget":int(post.get("extra_fulltrack_pass_budget",0)),
                        "rounds":post.get("rounds",[]),
                        "verification_checks":post.get("verification_checks",[]),
                        "candidates":post.get("candidates",[]),
                        "decisions":post.get("decisions",[]),
                    }
                    rp_incomplete.write_text(
                        json.dumps(rd_incomplete,ensure_ascii=False,indent=2),
                        encoding="utf-8"
                    )
                if mode=="standard":
                    rounds_now=post.get("rounds",[]) or []
                    last=rounds_now[-1] if rounds_now else {}
                    if (last.get("phase")=="adaptive_final_verification"
                            and int(last.get("candidate_count",0) or 0)>0):
                        raise RuntimeError(
                            "standard fast speech audit exhausted adaptive full-track passes; "
                            f"{int(last.get('candidate_count',0) or 0)} dense-speech candidates remain"
                        )
                    raise RuntimeError(
                        "standard fast speech audit still has dense-speech joins; not marking complete"
                    )
                raise RuntimeError("aggressive speech audit did not converge; not marking complete")

            # A standard-mode track can legitimately collapse to "all dense
            # speech". Treat that as an intentional whole-track discard, not
            # an error and never export an empty/meaningless FLAC.
            if mode=="standard" and post.get("reject_all_dense_speech",False):
                work_path=Path(rep["output"])
                stale_flac=work_path.with_suffix(".flac")
                if stale_flac.exists():
                    archive=out_dir/"_rejected_previous"
                    archive.mkdir(parents=True,exist_ok=True)
                    dst=archive/(stale_flac.stem+"_dense_speech_previous"+stale_flac.suffix)
                    if dst.exists():
                        dst.unlink()
                    stale_flac.replace(dst)
                work_path.unlink(missing_ok=True)

                first_removed=sum(b-a for a,b in rep["cuts"])
                post_removed=float(post.get("removed_seconds",0.0))
                rp=out_dir/f"{artifact_base}_report.json"
                if rp.exists():
                    rd=json.loads(rp.read_text(encoding="utf-8"))
                    rd["output"]=""
                    rd["mode"]=mode
                    rd["status"]="REJECT_DENSE_SPEECH"
                    rd["resume_identity"]=_standard_resume_identity(src)
                    rd["target_content_gate"]=target
                    rd["target_gap_audit"]=gap_audit
                    rd["post_audit"]={
                        "mode":mode,"applied":True,"converged":True,
                        "reject_all_dense_speech":True,
                        "near_all_dense_speech_reject":bool(post.get("near_all_dense_speech_reject",False)),
                        "near_all_dense_speech_ratio":float(post.get("near_all_dense_speech_ratio",0.0)),
                        "near_all_dense_speech_threshold":float(post.get("near_all_dense_speech_threshold",0.0)),
                        "engine":post.get("engine",""),
                        "verification_scope":post.get("verification_scope",""),
                        "removed_seconds":post_removed,
                        "speech_removed_seconds":float(post.get("speech_removed_seconds",post_removed)),
                        "join_removed_seconds":float(post.get("join_removed_seconds",0.0)),
                        "cuts":post.get("cuts",[]),
                        "candidates":post.get("candidates",[]),
                        "verification_checks":post.get("verification_checks",[]),
                        "decisions":post.get("decisions",[]),
                        "extra_fulltrack_triggered":bool(post.get("extra_fulltrack_triggered",False)),
                        "extra_fulltrack_trigger_ratio":float(post.get("extra_fulltrack_trigger_ratio",0.0)),
                        "extra_fulltrack_trigger_candidate_count":int(post.get("extra_fulltrack_trigger_candidate_count",0)),
                        "extra_fulltrack_passes":int(post.get("extra_fulltrack_passes",0)),
                        "extra_fulltrack_pass_budget":int(post.get("extra_fulltrack_pass_budget",0)),
                        "rounds":post.get("rounds",[]),
                    }
                    rp.write_text(json.dumps(rd,ensure_ascii=False,indent=2),encoding="utf-8")
                rows.append({
                    "source":str(src),"output":"","status":"REJECT_DENSE_SPEECH",
                    "mode":mode,
                    "target_gate_engine":target.get("engine","unknown"),
                    "target_gate_reason":target.get("reason",""),
                    "low_volume_count":len(rep.get("low_volume_candidates",[])),
                    "low_volume_candidate_s":round(sum(
                        float(x["end"])-float(x["start"])
                        for x in rep.get("low_volume_candidates",[])
                    ),3),
                    "discontinuous_count":len(rep.get("discontinuous_activity_candidates",[])),
                    "discontinuous_candidate_s":round(sum(
                        float(x["end"])-float(x["start"])
                        for x in rep.get("discontinuous_activity_candidates",[])
                    ),3),
                    "first_pass_removed_s":round(first_removed,3),
                    "post_audit_removed_s":round(post_removed,3),
                    "post_audit_speech_removed_s":round(float(post.get("speech_removed_seconds",post_removed)),3),
                    "join_convergence_removed_s":round(float(post.get("join_removed_seconds",0.0)),3),
                    "near_all_dense_speech_reject":bool(post.get("near_all_dense_speech_reject",False)),
                    "near_all_dense_speech_ratio":round(float(post.get("near_all_dense_speech_ratio",0.0)),6),
                    "removed_s":round(first_removed+post_removed,3),
                })
                rejected+=1
                log(f"Dense-speech whole-track discard: {src.name}")
                continue

            final_cleanup={
                "engine":"final_quiet_auditok_discontinuity_converge_v2",
                "max_edit_passes":int(FINAL_STANDARD_CLEANUP_MAX_PASSES),
                "converged":True,"applied":False,"reject_all":False,
                "removed_seconds":0.0,"cleanup_removed_seconds":0.0,
                "join_removed_seconds":0.0,"passes":[],
            }
            if mode=="standard":
                final_cleanup=converge_final_standard_cleanup(
                    Path(rep["output"]),auditor=auditor,
                    max_passes=FINAL_STANDARD_CLEANUP_MAX_PASSES
                )
                if not final_cleanup.get("converged",False):
                    rp_incomplete=out_dir/f"{artifact_base}_report.json"
                    if rp_incomplete.exists():
                        rd_incomplete=json.loads(
                            rp_incomplete.read_text(encoding="utf-8")
                        )
                        rd_incomplete["mode"]=mode
                        rd_incomplete["final_cleanup_incomplete"]=final_cleanup
                        rp_incomplete.write_text(
                            json.dumps(rd_incomplete,ensure_ascii=False,indent=2),
                            encoding="utf-8"
                        )
                    raise RuntimeError(
                        "final quiet/discontinuity cleanup did not converge; "
                        "not marking complete"
                    )

                if final_cleanup.get("reject_all",False):
                    work_path=Path(rep["output"])
                    stale_flac=work_path.with_suffix(".flac")
                    archived=[]
                    for stale in (stale_flac,work_path):
                        if not stale.exists():
                            continue
                        archive=out_dir/"_rejected_previous"
                        archive.mkdir(parents=True,exist_ok=True)
                        dst=archive/(
                            stale.stem+"_post_speech_quiet_discontinuous_previous"+
                            stale.suffix
                        )
                        n=1
                        while dst.exists():
                            dst=archive/(
                                stale.stem+
                                f"_post_speech_quiet_discontinuous_previous{n}"+
                                stale.suffix
                            )
                            n+=1
                        stale.replace(dst)
                        archived.append(str(dst))
                    rp=out_dir/f"{artifact_base}_report.json"
                    if rp.exists():
                        rd=json.loads(rp.read_text(encoding="utf-8"))
                        rd["output"]=""
                        rd["mode"]=mode
                        rd["status"]="REJECT_QUIET_OR_DISCONTINUOUS"
                        rd["resume_identity"]=_standard_resume_identity(src)
                        rd["post_audit"]={
                            "mode":mode,
                            "engine":post.get("engine",""),
                            "converged":True,
                            "removed_seconds":float(post.get("removed_seconds",0.0)),
                            "speech_removed_seconds":float(
                                post.get("speech_removed_seconds",0.0)
                            ),
                            "join_removed_seconds":float(
                                post.get("join_removed_seconds",0.0)
                            ),
                        }
                        rd["final_cleanup"]=final_cleanup
                        rd["archived_previous"]=archived
                        rp.write_text(
                            json.dumps(rd,ensure_ascii=False,indent=2),
                            encoding="utf-8"
                        )
                    first_removed=sum(b-a for a,b in rep.get("cuts",[]))
                    post_removed=float(post.get("removed_seconds",0.0))
                    cleanup_removed=float(
                        final_cleanup.get("removed_seconds",0.0)
                    )
                    rows.append({
                        "source":str(src),"output":"",
                        "status":"REJECT_QUIET_OR_DISCONTINUOUS",
                        "mode":mode,
                        "first_pass_removed_s":round(first_removed,3),
                        "post_audit_removed_s":round(post_removed,3),
                        "final_cleanup_removed_s":round(cleanup_removed,3),
                        "final_cleanup_converged":True,
                        "removed_s":round(
                            first_removed+post_removed+cleanup_removed,3
                        ),
                    })
                    rejected+=1
                    log(
                        "Post-speech quiet/discontinuous whole-track discard: "
                        f"{src.name}"
                    )
                    continue

            # All destructive edits/audits are complete. Keep WAV only as the
            # internal working format, then export a lossless compressed FLAC.
            final_path,export_meta=finalize_lossless_flac(Path(rep["output"]),log)
            rep["output"]=str(final_path)
            final_duration_s=float(probe(final_path)[0])
            rep["final_duration_s"]=final_duration_s

            # Append post-audit + join-convergence evidence to the normal report.
            rp=out_dir/f"{artifact_base}_report.json"
            if rp.exists():
                rd=json.loads(rp.read_text(encoding="utf-8"))
                rd["output"]=str(final_path)
                rd["mode"]=mode
                rd["status"]="OK"
                if mode=="standard":
                    rd["resume_identity"]=_standard_resume_identity(src)
                rd["final_duration_s"]=final_duration_s
                rd["export"]=export_meta
                rd["target_content_gate"]=target
                rd["target_gap_audit"]=gap_audit
                rd["preference_v10_policy"]=pref_v9
                rd["final_cleanup"]=final_cleanup
                rd["post_audit"]={
                    "mode":mode,
                    "applied":bool(post.get("applied")),
                    "converged":bool(post.get("converged",True)),
                    "removed_seconds":float(post.get("removed_seconds",0.0)),
                    "speech_removed_seconds":float(post.get(
                        "speech_removed_seconds",
                        max(0.0,float(post.get("removed_seconds",0.0))-
                            float(post.get("join_removed_seconds",0.0)))
                    )),
                    "join_removed_seconds":float(post.get(
                        "join_removed_seconds",join_conv.get("removed_seconds",0.0)
                    )),
                    "extra_fulltrack_triggered":bool(post.get("extra_fulltrack_triggered",False)),
                    "extra_fulltrack_trigger_ratio":float(post.get("extra_fulltrack_trigger_ratio",0.0)),
                    "extra_fulltrack_trigger_candidate_count":int(post.get("extra_fulltrack_trigger_candidate_count",0)),
                    "extra_fulltrack_passes":int(post.get("extra_fulltrack_passes",0)),
                    "extra_fulltrack_pass_budget":int(post.get("extra_fulltrack_pass_budget",0)),
                    "secondary_vad_residual_engine":str(
                        (post.get("secondary_vad_residual") or {}).get("engine","")
                    ),
                    "secondary_vad_base_candidate_count":len(
                        (post.get("secondary_vad_residual") or {}).get("base_candidates",[]) or []
                    ),
                    "secondary_vad_verified_candidate_count":len(
                        (post.get("secondary_vad_residual") or {}).get("candidates",[]) or []
                    ),
                    "secondary_vad_removed_seconds":float(
                        (post.get("secondary_vad_residual") or {}).get("removed_seconds",0.0)
                    ),
                    "joint_removed_seconds":float(post.get("joint_removed_seconds",0.0)),
                    "cuts":post.get("cuts",[]),
                    "candidates":post.get("candidates",[]),
                    "verification_checks":post.get("verification_checks",[]),
                    "decisions":post.get("decisions",[]),
                    "rounds":post.get("rounds",[]),
                    "join_convergence":join_conv,
                    "long_track_fast":bool(post.get("long_track_fast",False)),
                    "timing_seconds":post.get("timing_seconds",{}),
                }
                rp.write_text(json.dumps(rd,ensure_ascii=False,indent=2),encoding="utf-8")
            first_removed=sum(b-a for a,b in rep["cuts"])
            post_removed=float(post.get("removed_seconds",0.0))
            join_removed=float(post.get(
                "join_removed_seconds",join_conv.get("removed_seconds",0.0)
            ))
            speech_removed=float(post.get(
                "speech_removed_seconds",max(0.0,post_removed-join_removed)
            ))
            rows.append({"source":str(src),"output":rep["output"],"status":"OK",
                         "mode":mode,
                         "target_gate_engine":target.get("engine","unknown"),
                         "target_gate_max":round(float(target.get("max_score",0)),6),
                         "target_gate_mean":round(float(target.get("mean_score",0)),6),
                         "target_gate_median":round(float(target.get("median_score",0)),6),
                         "target_gate_speech_mean":round(float(target.get("speech_mean",0)),6),
                         "target_gate_hits":int(target.get("target_hits_ge_0_5",0)),
                         "reference_margin_median":round(float(target.get("reference_margin_median",0)),6),
                         "reference_hits_ge_0_05":int(target.get("reference_hits_ge_0_05",0)),
                         "reference_hits_ge_0_10":int(target.get("reference_hits_ge_0_10",0)),
                         "specific_hits_ge_0_05":int(target.get("specific_hits_ge_0_05",0)),
                         "specific_hits_ge_0_10":int(target.get("specific_hits_ge_0_10",0)),
                         "hard_negative_margin_median":round(float(target.get("hard_negative_margin_median",0)),6),
                         "target_gate_reason":target.get("reason",""),
                         "asmr_sed_rescue":bool(target.get("secondary_asmr_sed",{}).get("support",False)),
                         "asmr_sed_mouth_hits_ge_0_10":int(target.get("secondary_asmr_sed",{}).get("mouth_hits_ge_0_10",0)),
                         "asmr_sed_mouth_fraction_max":round(float(target.get("secondary_asmr_sed",{}).get("mouth_fraction_max",0)),6),
                         "target_gap_count":len(gap_cuts),
                         "target_gap_candidate_s":round(sum(float(x["end"])-float(x["start"]) for x in gap_cuts),3),
                         "preference_v10_engine":str(pref_v9.get("schema","")) if isinstance(pref_v9,dict) else "",
                         "preference_v10_veto_windows":int(pref_v9.get("veto_window_count",0) or 0) if isinstance(pref_v9,dict) else 0,
                         "preference_v10_cut_count":len(pref_v9_cuts),
                         "preference_v10_cut_s":round(sum(float(x["end"])-float(x["start"]) for x in pref_v9_cuts),3),
                         "low_volume_count":len(rep.get("low_volume_candidates",[])),
                         "low_volume_candidate_s":round(sum(
                             float(x["end"])-float(x["start"])
                             for x in rep.get("low_volume_candidates",[])
                         ),3),
                         "discontinuous_count":len(rep.get("discontinuous_activity_candidates",[])),
                         "discontinuous_candidate_s":round(sum(
                             float(x["end"])-float(x["start"])
                             for x in rep.get("discontinuous_activity_candidates",[])
                         ),3),
                         "first_pass_removed_s":round(first_removed,3),
                         "post_audit_removed_s":round(post_removed,3),
                         "post_audit_speech_removed_s":round(speech_removed,3),
                         "join_convergence_removed_s":round(join_removed,3),
                         "post_audit_extra_fulltrack":bool(post.get("extra_fulltrack_triggered",False)),
                         "post_audit_extra_fulltrack_ratio":round(float(post.get("extra_fulltrack_trigger_ratio",0.0)),4),
                         "post_audit_extra_fulltrack_candidate_count":int(post.get("extra_fulltrack_trigger_candidate_count",0)),
                         "post_audit_extra_fulltrack_passes":int(post.get("extra_fulltrack_passes",0)),
                         "post_audit_extra_fulltrack_pass_budget":int(post.get("extra_fulltrack_pass_budget",0)),
                         "post_audit_secondary_vad":bool(
                             (post.get("secondary_vad_residual") or {}).get("base_candidates",[])
                         ),
                         "post_audit_secondary_vad_base_candidate_count":len(
                             (post.get("secondary_vad_residual") or {}).get("base_candidates",[]) or []
                         ),
                         "post_audit_secondary_vad_verified_candidate_count":len(
                             (post.get("secondary_vad_residual") or {}).get("candidates",[]) or []
                         ),
                         "post_audit_secondary_vad_removed_s":round(float(
                             (post.get("secondary_vad_residual") or {}).get("removed_seconds",0.0)
                         ),3),
                         "post_audit_long_track_fast":bool(post.get("long_track_fast",False)),
                         "post_audit_total_s":round(float(
                             (post.get("timing_seconds") or {}).get("total",0.0)
                         ),3),
                         "post_audit_primary_fulltrack_s":round(float(
                             (post.get("timing_seconds") or {}).get("primary_fulltrack",0.0)
                         ),3),
                         "post_audit_secondary_fulltrack_s":round(float(
                             (post.get("timing_seconds") or {}).get("secondary_fulltrack",0.0)
                         ),3),
                         "post_audit_base_discovery_wall_s":round(float(
                             (post.get("timing_seconds") or {}).get("base_discovery_wall",0.0)
                         ),3),
                         "post_audit_primary_verify_s":round(float(
                             (post.get("timing_seconds") or {}).get("primary_verify",0.0)
                         ),3),
                         "post_audit_secondary_verify_s":round(float(
                             (post.get("timing_seconds") or {}).get("secondary_verify",0.0)
                         ),3),
                         "post_audit_parallel_discovery":bool(
                             (post.get("timing_seconds") or {}).get("parallel_discovery",False)
                         ),
                         "post_audit_render_s":round(float(
                             (post.get("timing_seconds") or {}).get("render",0.0)
                         ),3),
                         "post_audit_join_verify_s":round(float(
                             (post.get("timing_seconds") or {}).get("join_verify",0.0)
                         ),3),
                         "final_cleanup_applied":bool(final_cleanup.get("applied",False)),
                         "final_cleanup_converged":bool(final_cleanup.get("converged",True)),
                         "final_cleanup_removed_s":round(float(
                             final_cleanup.get("removed_seconds",0.0)
                         ),3),
                         "final_cleanup_detector_removed_s":round(float(
                             final_cleanup.get("cleanup_removed_seconds",0.0)
                         ),3),
                         "final_cleanup_join_removed_s":round(float(
                             final_cleanup.get("join_removed_seconds",0.0)
                         ),3),
                         "join_converged":bool(join_conv.get("converged",True)),
                         "export_codec":export_meta.get("codec",""),
                         "export_size_mib":round(export_meta.get("output_bytes",0)/1024**2,3),
                         "export_ratio":round(float(export_meta.get("ratio",1.0)),4),
                         "final_duration_s":round(final_duration_s,3),
                         "removed_s":round(
                             first_removed+post_removed+
                             float(final_cleanup.get("removed_seconds",0.0)),3
                         )})
            if mode=="standard":
                post_clean_pending.append({
                    "src":src,"out_dir":out_dir,"artifact_base":artifact_base,
                    "final_path":final_path,"report_path":rp,"row":rows[-1],
                })
            ok+=1
        except Exception as e:
            log(f"失败: {src.name}: {e}")
            rows.append({"source":str(src),"output":"","status":"ERROR","error":str(e)})
            fail+=1
    # Standard v9 cleaning is intentionally content-agnostic.  Only after all
    # destructive edits and speech convergence are finished do we ask one
    # whole-track question: does the cleaned product still contain useful target
    # ASMR?  CLAP has no authority to cut intervals here.  Product publication
    # is precision-first: a raw reject is kept rejected unless independent
    # semantic evidence reaches TARGET_PRESENT_STRONG.
    if mode=="standard" and post_clean_pending:
        try:
            from clap_target_gate_bridge import evaluate_batch_cached
            post_results=evaluate_batch_cached(
                [x["final_path"] for x in post_clean_pending],log
            )

            # New decision-quality layer: two independent ASMR-specific
            # semantic signals.  It has whole-track rescue authority only:
            # strong positive evidence may prevent an old no-target false
            # reject; negative consensus is recorded but remains shadow-only
            # until first-seen blind validation.
            semantic_results={}
            try:
                from semantic_target_evidence_bridge import (
                    evaluate_batch_cached as evaluate_semantic_target_cached,
                )
                semantic_results=evaluate_semantic_target_cached(
                    [x["final_path"] for x in post_clean_pending],log
                )
            except Exception as semantic_exc:
                log(
                    "净化后语义目标证据不可用，保持旧目标二审判定 "
                    f"({type(semantic_exc).__name__}: {semantic_exc})"
                )

            from semantic_target_evidence import apply_to_old_clap_reject
            for item in post_clean_pending:
                src=item["src"]; out_dir=item["out_dir"]
                artifact_base=item["artifact_base"]; final_path=Path(item["final_path"])
                rp=Path(item["report_path"]); row=item["row"]
                raw=post_results.get(str(final_path.resolve()))
                if not isinstance(raw,dict):
                    audit={
                        "engine":POST_CLEAN_TARGET_GATE_ENGINE,
                        "policy_engine":POST_CLEAN_TARGET_POLICY_ENGINE,
                        "policy_decision":"KEEP_GATE_UNAVAILABLE",
                        "policy_reason":"missing_clap_result_retry_on_next_run",
                        "strict_target_publication_hold":True,
                        "strict_target_publication_reason":"target_specificity_evidence_unavailable",
                    }
                    row["post_clean_target_engine"]=POST_CLEAN_TARGET_GATE_ENGINE
                    row["post_clean_target_policy_engine"]=POST_CLEAN_TARGET_POLICY_ENGINE
                    row["post_clean_target_policy_decision"]="KEEP_GATE_UNAVAILABLE"
                    row["post_clean_target_policy_reason"]=audit["policy_reason"]
                    if rp.exists():
                        rd=json.loads(rp.read_text(encoding="utf-8"))
                        rd["post_clean_target_gate"]=audit
                        rp.write_text(json.dumps(rd,ensure_ascii=False,indent=2),encoding="utf-8")
                    log(f"净化后目标二审: {src.name} 无 CLAP 结果，保留并等待下次重试")
                    continue

                reject_reason=_post_clean_target_reject_reason(raw)
                semantic=semantic_results.get(str(final_path.resolve()))
                reject_reason,semantic_policy=apply_to_old_clap_reject(
                    reject_reason,raw,semantic
                )

                audit=dict(raw)
                audit["engine"]=POST_CLEAN_TARGET_GATE_ENGINE
                audit["policy_engine"]=POST_CLEAN_TARGET_POLICY_ENGINE
                audit["semantic_target_evidence"]=semantic
                audit["semantic_target_policy"]=semantic_policy
                semantic_state=(
                    semantic.get("state","")
                    if isinstance(semantic,dict) else ""
                )
                strict_target_hold=(semantic_state!="TARGET_PRESENT_STRONG")
                audit["strict_target_publication_hold"]=strict_target_hold
                audit["strict_target_publication_reason"]=(
                    "semantic_target_present_strong"
                    if not strict_target_hold
                    else (
                        f"strict_earlick_requires_target_present_strong:{semantic_state or 'MISSING'}"
                    )
                )
                if reject_reason:
                    audit["policy_decision"]="REJECT_NO_TARGET_CONTENT"
                    audit["policy_reason"]=reject_reason
                else:
                    audit["policy_decision"]="KEEP"
                    if semantic_policy=="semantic_target_rescue":
                        audit["policy_reason"]="semantic_target_rescue"
                    elif raw.get("accepted",False):
                        audit["policy_reason"]="accepted_by_clap"
                    else:
                        audit["policy_reason"]="raw_clap_reject_without_strong_semantic_rescue"

                row["post_clean_target_engine"]=POST_CLEAN_TARGET_GATE_ENGINE
                row["post_clean_target_policy_engine"]=POST_CLEAN_TARGET_POLICY_ENGINE
                row["post_clean_target_policy_decision"]=audit["policy_decision"]
                row["post_clean_target_policy_reason"]=audit["policy_reason"]
                row["post_clean_semantic_state"]=semantic_state
                row["strict_target_publication_hold"]=strict_target_hold
                row["strict_target_publication_reason"]=audit["strict_target_publication_reason"]
                row["post_clean_semantic_reason"]=(
                    semantic.get("reason","") if isinstance(semantic,dict) else ""
                )
                row["post_clean_semantic_policy"]=semantic_policy
                quality_shadow=None
                if not reject_reason:
                    try:
                        quality_shadow=_product_quality_target_anchor_shadow_for_path(
                            final_path,audit
                        )
                    except Exception as quality_exc:
                        quality_shadow={
                            "engine":"product_quality_target_anchor_v2_global_median_guard",
                            "authority":"TARGET_ANCHORED_SHORT_ISLAND_SHADOW",
                            "status":"ERROR",
                            "error":f"{type(quality_exc).__name__}: {quality_exc}",
                            "candidate_count":0,"reject_count":0,
                            "candidates":[],"reject_intervals":[],
                        }
                    audit["product_quality_target_anchor_shadow"]=quality_shadow
                    row["product_quality_target_anchor_candidates"]=int(
                        quality_shadow.get("candidate_count",0) or 0
                    )
                    row["product_quality_target_anchor_rejects_shadow"]=int(
                        quality_shadow.get("reject_count",0) or 0
                    )
                    row["product_quality_target_anchor_reject_intervals_shadow"]=(
                        quality_shadow.get("reject_intervals",[]) or []
                    )

                row["post_clean_target_raw_decision"]=raw.get("decision","")
                row["post_clean_target_raw_accepted"]=bool(raw.get("accepted",False))
                row["post_clean_target_mean"]=round(float(raw.get("mean_score",0.0) or 0.0),6)
                row["post_clean_target_median"]=round(float(raw.get("median_score",0.0) or 0.0),6)
                row["post_clean_target_speech_mean"]=round(float(raw.get("speech_mean",0.0) or 0.0),6)
                row["post_clean_reference_hits_ge_0_05"]=int(raw.get("reference_hits_ge_0_05",0) or 0)
                row["post_clean_specific_hits_ge_0_05"]=int(raw.get("specific_hits_ge_0_05",0) or 0)
                row["post_clean_hard_negative_margin_median"]=round(
                    float(raw.get("hard_negative_margin_median",0.0) or 0.0),6
                )
                row["post_clean_strong_positive_hits"]=int(raw.get("strong_positive_hits",0) or 0)

                archived=""
                if reject_reason:
                    archive=out_dir/"_rejected_previous"
                    archive.mkdir(parents=True,exist_ok=True)
                    dst=archive/(final_path.stem+"_postclean_no_target_previous"+final_path.suffix)
                    n=1
                    while dst.exists():
                        dst=archive/(final_path.stem+f"_postclean_no_target_previous{n}"+final_path.suffix)
                        n+=1
                    final_path.replace(dst)
                    archived=str(dst)
                    row["output"]=""
                    row["status"]="REJECT_NO_TARGET_CONTENT"
                    row["archived_previous"]=archived
                    ok=max(0,ok-1); rejected+=1
                    log(f"净化后整轨丢弃: {src.name} —— {reject_reason}")
                else:
                    log(
                        f"净化后目标二审保留: {src.name} —— "
                        f"{audit['policy_reason']}"
                    )

                if rp.exists():
                    rd=json.loads(rp.read_text(encoding="utf-8"))
                    rd["post_clean_target_gate"]=audit
                    if reject_reason:
                        rd["status"]="REJECT_NO_TARGET_CONTENT"
                        rd["output"]=""
                        previous=rd.get("archived_previous",[]) or []
                        if isinstance(previous,str):
                            previous=[previous] if previous else []
                        elif not isinstance(previous,list):
                            previous=[]
                        rd["archived_previous"]=list(dict.fromkeys(previous+[archived]))
                    else:
                        rd["status"]="OK"
                        rd["output"]=str(final_path)
                    rd["resume_identity"]=_standard_resume_identity(src)
                    rp.write_text(json.dumps(rd,ensure_ascii=False,indent=2),encoding="utf-8")
        except Exception as e:
            log(f"净化后目标二审不可用，标准模式 fail-open 保留 ({type(e).__name__}: {e})")
            for item in post_clean_pending:
                rp=Path(item["report_path"]); row=item["row"]
                audit={
                    "engine":POST_CLEAN_TARGET_GATE_ENGINE,
                    "policy_engine":POST_CLEAN_TARGET_POLICY_ENGINE,
                    "policy_decision":"KEEP_GATE_UNAVAILABLE",
                    "policy_reason":"clap_gate_error_retry_on_next_run",
                    "strict_target_publication_hold":True,
                    "strict_target_publication_reason":"target_specificity_gate_error",
                    "error":f"{type(e).__name__}: {e}",
                }
                row["post_clean_target_engine"]=POST_CLEAN_TARGET_GATE_ENGINE
                row["post_clean_target_policy_engine"]=POST_CLEAN_TARGET_POLICY_ENGINE
                row["post_clean_target_policy_decision"]="KEEP_GATE_UNAVAILABLE"
                row["post_clean_target_policy_reason"]=audit["policy_reason"]
                if rp.exists():
                    rd=json.loads(rp.read_text(encoding="utf-8"))
                    rd["post_clean_target_gate"]=audit
                    rp.write_text(json.dumps(rd,ensure_ascii=False,indent=2),encoding="utf-8")

    # Final preference gate: a product may contain strong target ASMR yet still
    # be unusable when loud human vocal events dominate nearly the whole track.
    # LAION vocal-burst has whole-track veto authority only at a deliberately
    # narrow sample-consensus threshold; it never cuts intervals.
    if mode=="standard" and post_clean_pending:
        vocal_pending=[
            item for item in post_clean_pending
            if item["row"].get("status")=="OK"
               and Path(item["final_path"]).is_file()
        ]
        if vocal_pending:
            try:
                from vocal_prominence_gate_bridge import (
                    evaluate_batch_cached as evaluate_vocal_prominence_batch_cached,
                )
                vocal_results={}
                vocal_scan_paths=[]
                semantic_reuse_count=0
                for _item in vocal_pending:
                    _path=Path(_item["final_path"]).resolve()
                    _semantic=semantic_results.get(str(_path))
                    _reused=_semantic_vocal_gate_reuse(_semantic)
                    if isinstance(_reused,dict):
                        vocal_results[str(_path)]=_reused
                        semantic_reuse_count+=1
                    else:
                        vocal_scan_paths.append(_path)
                if semantic_reuse_count:
                    log(
                        f"人声突出度 gate: 复用语义 LAION sample24 "
                        f"{semantic_reuse_count}/{len(vocal_pending)}"
                    )
                if vocal_scan_paths:
                    vocal_results.update(
                        evaluate_vocal_prominence_batch_cached(
                            vocal_scan_paths,log
                        )
                    )

                # Independent expensive confirmation is conditional.  The old
                # gate remains the cheap broad screener; only its broad positives
                # that are not already rejected pay x3c + YAMNet cost.
                dual_results={}
                dual_paths=[]
                for _item in vocal_pending:
                    _path=Path(_item["final_path"]).resolve()
                    _raw=vocal_results.get(str(_path))
                    if (isinstance(_raw,dict)
                            and _needs_dual_vocal_confirmation(_raw)
                            and _vocal_prominence_reject_reason(_raw) is None):
                        # v2 now reuses its already-computed sample24
                        # VoiceCLAP embeddings for X3+YAMNet.  Prefer that
                        # exact-equivalent result; if it is absent or the
                        # shared path failed, retain the legacy independent
                        # dual worker as an automatic fallback.
                        _shared=_raw.get("shared_dual_confirmation")
                        if isinstance(_shared,dict):
                            dual_results[str(_path)]=_shared
                        else:
                            dual_paths.append(_path)
                if dual_paths:
                    from dual_vocal_gate_bridge import (
                        evaluate_batch_cached as evaluate_dual_vocal_batch_cached,
                    )
                    dual_results.update(
                        evaluate_dual_vocal_batch_cached(dual_paths,log)
                    )

                # Boundary escalation (6-11/24) is returned by the same dual
                # worker, so no second x3c/YAMNet model load is needed.
                boundary_salvage={}
                boundary_salvage_paths=[]
                for _item in vocal_pending:
                    _path=Path(_item["final_path"]).resolve()
                    _dual=dual_results.get(str(_path))
                    if not _dual_vocal_needs_salvage(_dual):
                        continue
                    _plan=_dual_vocal_boundary_plan(_dual)
                    _out_dir=Path(_item["out_dir"])
                    _archive=_out_dir/"_superseded_previous"
                    _archive.mkdir(parents=True,exist_ok=True)
                    _bak=_archive/(_path.stem+"_pre_dual_boundary_auto"+_path.suffix)
                    _n=1
                    while _bak.exists():
                        _bak=_archive/(
                            _path.stem+f"_pre_dual_boundary_auto{_n}"+_path.suffix
                        )
                        _n+=1
                    try:
                        shutil.copy2(_path,_bak)
                        _render=_apply_dual_vocal_keep_segments(
                            _path,_plan.get("salvage_keep_segments",[])
                        )
                        if _render.get("reject_all"):
                            raise RuntimeError("dual boundary salvage produced no keep segments")
                        _cleanup=converge_final_standard_cleanup(
                            _path,max_passes=FINAL_STANDARD_CLEANUP_MAX_PASSES
                        )
                        _info={
                            "backup":str(_bak),
                            "render":_render,
                            "final_cleanup":_cleanup,
                            "post_target_gate":None,
                            "rollback":False,
                        }
                        boundary_salvage[str(_path)]=_info
                        boundary_salvage_paths.append(_path)
                        _dual["boundary_salvage"]=_info
                    except Exception as _exc:
                        try:
                            if _bak.exists():
                                shutil.copy2(_bak,_path)
                        except Exception:
                            pass
                        _plan["action"]="KEEP_REVIEW_BOUNDARY"
                        _dual["boundary_salvage"]={
                            "backup":str(_bak),
                            "rollback":True,
                            "error":f"{type(_exc).__name__}: {_exc}",
                        }
                        log(f"dual vocal boundary salvage 失败并回滚: {_path.name}: {_exc}")

                if boundary_salvage_paths:
                    from clap_target_gate_bridge import (
                        evaluate_batch_cached as evaluate_boundary_target_batch_cached,
                    )
                    _post=evaluate_boundary_target_batch_cached(
                        boundary_salvage_paths,log
                    )
                    for _path in boundary_salvage_paths:
                        _key=str(_path.resolve())
                        _dual=dual_results.get(_key) or {}
                        _plan=_dual_vocal_boundary_plan(_dual)
                        _info=boundary_salvage.get(_key) or {}
                        _gate=_post.get(_key)
                        if not isinstance(_gate,dict):
                            _bak=Path(_info.get("backup",""))
                            try:
                                if _bak.exists():
                                    shutil.copy2(_bak,_path)
                            except Exception:
                                pass
                            _info["rollback"]=True
                            _info["post_target_gate_error"]="missing_result"
                            _plan["action"]="KEEP_REVIEW_BOUNDARY"
                            log(f"dual vocal boundary target gate 无结果并回滚: {_path.name}")
                            continue
                        _info["post_target_gate"]=_gate
                        _post_reason=_post_clean_target_reject_reason(_gate)
                        if _post_reason:
                            _info["post_target_reject_reason"]=_post_reason
                            _plan["action"]="REJECT_AFTER_SALVAGE_NO_TARGET"
                        else:
                            _plan["action"]="SALVAGED_KEEP"
                            log(
                                f"dual vocal boundary 自动清理通过: {_path.name} — "
                                f"segments={len(_plan.get('salvage_keep_segments',[]))}, "
                                f"keep={float(_plan.get('salvage_keep_fraction',0.0)):.3f}"
                            )

                for item in vocal_pending:
                    src=item["src"]; out_dir=item["out_dir"]
                    artifact_base=item["artifact_base"]
                    final_path=Path(item["final_path"])
                    rp=Path(item["report_path"]); row=item["row"]
                    raw=vocal_results.get(str(final_path.resolve()))
                    if not isinstance(raw,dict):
                        audit={
                            "engine":VOCAL_PROMINENCE_GATE_ENGINE,
                            "policy_decision":"KEEP_GATE_UNAVAILABLE",
                            "policy_reason":"missing_vocal_prominence_result_retry_on_next_run",
                        }
                        row["vocal_prominence_engine"]=VOCAL_PROMINENCE_GATE_ENGINE
                        row["vocal_prominence_policy_decision"]="KEEP_GATE_UNAVAILABLE"
                        row["vocal_prominence_policy_reason"]=audit["policy_reason"]
                        if rp.exists():
                            rd=json.loads(rp.read_text(encoding="utf-8"))
                            rd["vocal_prominence_gate"]=audit
                            rp.write_text(
                                json.dumps(rd,ensure_ascii=False,indent=2),
                                encoding="utf-8",
                            )
                        log(f"人声突出度二审: {src.name} 无结果，保留并等待下次重试")
                        continue

                    audit=dict(raw)
                    # The promoted dual result is stored once below as the
                    # canonical dual_confirmation.  Avoid duplicating hundreds
                    # of sample rows inside the final report.
                    audit.pop("shared_dual_confirmation",None)
                    if (_needs_dual_vocal_confirmation(raw)
                            and _vocal_prominence_reject_reason(raw) is None):
                        dual_raw=dual_results.get(str(final_path.resolve()))
                        if not isinstance(dual_raw,dict):
                            dual_audit={
                                "engine":"laion_x3c_yamnet_sample24_v1",
                                "policy_decision":"KEEP_GATE_UNAVAILABLE",
                                "policy_reason":"missing_dual_vocal_result_retry_on_next_run",
                            }
                            audit["dual_confirmation"]=dual_audit
                            audit["engine"]=VOCAL_PROMINENCE_GATE_ENGINE
                            audit["policy_decision"]="KEEP_GATE_UNAVAILABLE"
                            audit["policy_reason"]=dual_audit["policy_reason"]
                            row["vocal_prominence_engine"]=VOCAL_PROMINENCE_GATE_ENGINE
                            row["vocal_prominence_policy_decision"]="KEEP_GATE_UNAVAILABLE"
                            row["vocal_prominence_policy_reason"]=dual_audit["policy_reason"]
                            if rp.exists():
                                rd=json.loads(rp.read_text(encoding="utf-8"))
                                rd["vocal_prominence_gate"]=audit
                                rd["resume_identity"]=_standard_resume_identity(src)
                                rp.write_text(
                                    json.dumps(rd,ensure_ascii=False,indent=2),
                                    encoding="utf-8",
                                )
                            log(f"dual vocal gate 无结果，fail-open 保留并等待下次重试: {src.name}")
                            continue
                        dual_audit=dict(dual_raw)
                        if _dual_vocal_boundary_pending(dual_raw):
                            dual_audit["policy_decision"]="KEEP_GATE_UNAVAILABLE"
                            dual_audit["policy_reason"]="dual_vocal_boundary_unresolved"
                            audit["dual_confirmation"]=dual_audit
                            audit["engine"]=VOCAL_PROMINENCE_GATE_ENGINE
                            audit["policy_decision"]="KEEP_GATE_UNAVAILABLE"
                            audit["policy_reason"]=dual_audit["policy_reason"]
                            row["vocal_prominence_engine"]=VOCAL_PROMINENCE_GATE_ENGINE
                            row["vocal_prominence_policy_decision"]="KEEP_GATE_UNAVAILABLE"
                            row["vocal_prominence_policy_reason"]=dual_audit["policy_reason"]
                            row["dual_vocal_boundary_action"]=(
                                _dual_vocal_boundary_plan(dual_raw).get("action","")
                            )
                            if rp.exists():
                                rd=json.loads(rp.read_text(encoding="utf-8"))
                                rd["vocal_prominence_gate"]=audit
                                rd["resume_identity"]=_standard_resume_identity(src)
                                rp.write_text(
                                    json.dumps(rd,ensure_ascii=False,indent=2),
                                    encoding="utf-8",
                                )
                            log(f"dual vocal boundary 未闭合，保留并标记复核: {src.name}")
                            continue
                        dual_reason=_dual_vocal_reject_reason(dual_raw)
                        dual_audit["policy_decision"]=(
                            "REJECT_VOCAL_PROMINENCE" if dual_reason else "KEEP"
                        )
                        dual_audit["policy_reason"]=(
                            dual_reason if dual_reason
                            else "below_dual_vocal_reject_threshold"
                        )
                        audit["dual_confirmation"]=dual_audit

                    reject_reason=_vocal_prominence_reject_reason(audit)

                    # The legacy whole-track vocal gate is known to mistake some
                    # desired wet/licking ASMR for vocal bursts. V10 keeps V9's
                    # destructive veto unchanged, while allowing a V7-low window
                    # to contribute positive support only at the frozen q>=0.91
                    # machine-rescue boundary. This authority is whole-track
                    # rescue only; it never cancels interval speech/quiet cuts.
                    v10_final_support=None
                    if reject_reason:
                        try:
                            from v11_preference_guard_bridge import (
                                evaluate_batch_cached as evaluate_v10_final_cached,
                            )
                            _v10_map=evaluate_v10_final_cached([final_path],log)
                            _v10=_v10_map.get(str(final_path.resolve()))
                            if isinstance(_v10,dict):
                                _v10_keep_count=int(
                                    _v10.get("v10_keep_count",
                                        _v10.get("v9_keep_count",
                                            max(0,int(_v10.get("v7_keep_count",0) or 0)
                                                -int(_v10.get("veto_window_count",0) or 0))
                                        )
                                    ) or 0
                                )
                                v10_final_support={
                                    "engine":"user_preference_v10_final_product_support_v1",
                                    "authority":"RESCUE_WHOLE_TRACK_VOCAL_REJECT_ONLY",
                                    "v7_keep_count":int(_v10.get("v7_keep_count",0) or 0),
                                    "v9_keep_count":int(_v10.get("v9_keep_count",0) or 0),
                                    "v10_keep_count":_v10_keep_count,
                                    "v10_rescue_window_count":int(_v10.get("rescue_window_count",0) or 0),
                                    "veto_window_count":int(_v10.get("veto_window_count",0) or 0),
                                    "rescued":bool(_v10_keep_count>0),
                                }
                                if _v10_keep_count>0:
                                    audit["vocal_reject_shadow_reason"]=reject_reason
                                    reject_reason=None
                                    log(
                                        f"人声突出度整轨拒绝被 V10 最终成品正证据救回: "
                                        f"{src.name} (keep_windows={_v10_keep_count}, "
                                        f"machine_rescue={v10_final_support['v10_rescue_window_count']})"
                                    )
                        except Exception as _v10_exc:
                            v10_final_support={
                                "engine":"user_preference_v10_final_product_support_v1",
                                "authority":"RESCUE_WHOLE_TRACK_VOCAL_REJECT_ONLY",
                                "available":False,
                                "rescued":False,
                                "error":f"{type(_v10_exc).__name__}: {_v10_exc}",
                            }
                    if v10_final_support is not None:
                        audit["v10_final_product_support"]=v10_final_support

                    audit["engine"]=VOCAL_PROMINENCE_GATE_ENGINE
                    audit["policy_decision"]=(
                        "REJECT_VOCAL_PROMINENCE" if reject_reason else "KEEP"
                    )
                    audit["policy_reason"]=(
                        reject_reason
                        if reject_reason
                        else (
                            "v10_final_preference_support_rescue_from_vocal_prominence"
                            if isinstance(v10_final_support,dict)
                               and v10_final_support.get("rescued")
                            else "below_vocal_prominence_reject_threshold"
                        )
                    )
                    row["vocal_prominence_engine"]=VOCAL_PROMINENCE_GATE_ENGINE
                    row["vocal_prominence_policy_decision"]=audit["policy_decision"]
                    row["vocal_prominence_policy_reason"]=audit["policy_reason"]
                    row["vocal_prominence_strong_ratio"]=round(
                        float(raw.get("strong_vocal_ratio",0.0) or 0.0),6
                    )
                    row["vocal_prominence_vocal_median"]=round(
                        float(raw.get("vocal_median",0.0) or 0.0),6
                    )
                    row["vocal_prominence_mouth_median"]=round(
                        float(raw.get("mouth_median",0.0) or 0.0),6
                    )
                    dual_audit=audit.get("dual_confirmation") or {}
                    row["dual_vocal_policy_decision"]=dual_audit.get("policy_decision","")
                    row["dual_vocal_x3c_risky_count"]=dual_audit.get("x3c_risky_count","")
                    row["dual_vocal_joint_bad_count"]=dual_audit.get("joint_bad_count","")
                    row["dual_vocal_boundary_action"]=(
                        _dual_vocal_boundary_plan(dual_audit).get("action","")
                    )

                    terminal_tail_shadow=None
                    quiet_island_shadow=None
                    if not reject_reason:
                        try:
                            target_audit={}
                            _tail_rd={}
                            if rp.exists():
                                _tail_rd=json.loads(rp.read_text(encoding="utf-8"))
                                target_audit=_tail_rd.get("post_clean_target_gate") or {}
                            timeline_alignment=_product_quality_timeline_alignment(
                                final_path,target=target_audit,vocal=audit
                            )
                            audit["product_quality_timeline_alignment"]=timeline_alignment
                            if not timeline_alignment.get("aligned",False):
                                terminal_tail_shadow=_stale_local_quality_shadow(
                                    "product_quality_terminal_vocal_tail_shadow_v1",
                                    "SHADOW_ONLY_NO_DESTRUCTIVE_AUTHORITY",
                                    timeline_alignment,
                                    decision="SKIP_STALE_TIMELINE",proposal=None,
                                )
                                quiet_island_shadow=_stale_local_quality_shadow(
                                    "product_quality_quiet_island_shadow_v1",
                                    "SHADOW_ONLY_NO_DESTRUCTIVE_AUTHORITY",
                                    timeline_alignment,
                                    decision="SKIP_STALE_TIMELINE",
                                    proposal_count=0,proposals=[],
                                )
                            else:
                                from product_quality_terminal_tail import (
                                    evaluate_terminal_tail_shadow,
                                )
                                terminal_tail_shadow=evaluate_terminal_tail_shadow(
                                    target_audit,audit
                                )
                                from product_quality_quiet_island import (
                                    evaluate_quiet_island_shadow,
                                )
                                final_analysis=(
                                    (_tail_rd.get("final_cleanup") or {})
                                    .get("final_analysis") or {}
                                )
                                quiet_island_shadow=evaluate_quiet_island_shadow(
                                    final_analysis,target_audit,audit
                                )
                        except Exception as tail_exc:
                            terminal_tail_shadow={
                                "engine":"product_quality_terminal_vocal_tail_shadow_v1",
                                "authority":"SHADOW_ONLY_NO_DESTRUCTIVE_AUTHORITY",
                                "decision":"ERROR",
                                "proposal":None,
                                "error":f"{type(tail_exc).__name__}: {tail_exc}",
                            }
                            quiet_island_shadow={
                                "engine":"product_quality_quiet_island_shadow_v1",
                                "authority":"SHADOW_ONLY_NO_DESTRUCTIVE_AUTHORITY",
                                "decision":"ERROR",
                                "proposal_count":0,
                                "proposals":[],
                                "error":f"{type(tail_exc).__name__}: {tail_exc}",
                            }
                        audit["product_quality_terminal_tail_shadow"]=(
                            terminal_tail_shadow
                        )
                        audit["product_quality_quiet_island_shadow"]=(
                            quiet_island_shadow
                        )
                        _tail_proposal=terminal_tail_shadow.get("proposal") or {}
                        row["product_quality_terminal_tail_shadow_decision"]=(
                            terminal_tail_shadow.get("decision","")
                        )
                        row["product_quality_terminal_tail_shadow_start"]=(
                            _tail_proposal.get("start","")
                        )
                        row["product_quality_terminal_tail_shadow_span"]=(
                            _tail_proposal.get("span","")
                        )
                        row["product_quality_quiet_island_shadow_count"]=int(
                            quiet_island_shadow.get("proposal_count",0) or 0
                        )
                        row["product_quality_quiet_island_shadow_intervals"]=[
                            [x.get("start"),x.get("end")]
                            for x in quiet_island_shadow.get("proposals",[]) or []
                        ]

                    archived=""
                    if reject_reason:
                        archive=out_dir/"_rejected_previous"
                        archive.mkdir(parents=True,exist_ok=True)
                        dst=archive/(final_path.stem+"_vocal_prominence_previous"+final_path.suffix)
                        n=1
                        while dst.exists():
                            dst=archive/(final_path.stem+f"_vocal_prominence_previous{n}"+final_path.suffix)
                            n+=1
                        final_path.replace(dst)
                        archived=str(dst)
                        row["output"]=""
                        row["status"]="REJECT_VOCAL_PROMINENCE"
                        row["archived_previous"]=archived
                        ok=max(0,ok-1); rejected+=1
                        log(f"人声突出度整轨丢弃: {src.name} —— {reject_reason}")
                    else:
                        log(
                            f"人声突出度二审保留: {src.name} —— "
                            f"ratio={float(raw.get('strong_vocal_ratio',0.0) or 0.0):.3f}"
                        )

                    if rp.exists():
                        rd=json.loads(rp.read_text(encoding="utf-8"))
                        rd["vocal_prominence_gate"]=audit
                        _dual_report=audit.get("dual_confirmation") or {}
                        _salvage=_dual_report.get("boundary_salvage") or {}
                        if _salvage and not _salvage.get("rollback"):
                            rd["dual_vocal_boundary_salvage"]=_salvage
                            try:
                                rd["final_duration_s"]=float(probe(final_path)[0])
                                rd.setdefault("export",{})["output_bytes"]=final_path.stat().st_size
                            except Exception:
                                pass
                            previous=rd.get("archived_previous",[]) or []
                            if isinstance(previous,str):
                                previous=[previous] if previous else []
                            elif not isinstance(previous,list):
                                previous=[]
                            backup_path=str(_salvage.get("backup","") or "")
                            if backup_path:
                                rd["archived_previous"]=list(
                                    dict.fromkeys(previous+[backup_path])
                                )
                        if reject_reason:
                            rd["status"]="REJECT_VOCAL_PROMINENCE"
                            rd["output"]=""
                            previous=rd.get("archived_previous",[]) or []
                            if isinstance(previous,str):
                                previous=[previous] if previous else []
                            elif not isinstance(previous,list):
                                previous=[]
                            rd["archived_previous"]=list(
                                dict.fromkeys(previous+[archived])
                            )
                        else:
                            rd["status"]="OK"
                            rd["output"]=str(final_path)
                        rd["resume_identity"]=_standard_resume_identity(src)
                        rp.write_text(
                            json.dumps(rd,ensure_ascii=False,indent=2),
                            encoding="utf-8",
                        )
            except Exception as e:
                log(
                    "人声突出度二审不可用，标准模式 fail-open 保留 "
                    f"({type(e).__name__}: {e})"
                )
                for item in vocal_pending:
                    rp=Path(item["report_path"]); row=item["row"]
                    audit={
                        "engine":VOCAL_PROMINENCE_GATE_ENGINE,
                        "policy_decision":"KEEP_GATE_UNAVAILABLE",
                        "policy_reason":"vocal_prominence_gate_error_retry_on_next_run",
                        "error":f"{type(e).__name__}: {e}",
                    }
                    row["vocal_prominence_engine"]=VOCAL_PROMINENCE_GATE_ENGINE
                    row["vocal_prominence_policy_decision"]="KEEP_GATE_UNAVAILABLE"
                    row["vocal_prominence_policy_reason"]=audit["policy_reason"]
                    if rp.exists():
                        rd=json.loads(rp.read_text(encoding="utf-8"))
                        rd["vocal_prominence_gate"]=audit
                        rp.write_text(
                            json.dumps(rd,ensure_ascii=False,indent=2),
                            encoding="utf-8",
                        )
    # Put summary in the first batch output folder (never beside the sources).
    base=Path(summary_directory) if summary_directory is not None else destination(pairs[0][0],pairs[0][1])
    base.mkdir(parents=True,exist_ok=True)
    summary=base/("batch_summary_aggressive.csv" if mode=="aggressive" else "batch_summary.csv")
    existing_rows=[]
    if summary.exists():
        try:
            with summary.open("r",newline="",encoding="utf-8-sig") as f:
                existing_rows=list(csv.DictReader(f))
        except Exception as e:
            log(f"读取已有 batch_summary 失败，改为仅写本轮结果: {type(e).__name__}: {e}")
    summary_rows=merge_summary_rows(existing_rows,rows)
    cols=sorted({k for r in summary_rows for k in r})
    with summary.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(summary_rows)
    if first_seen_sources:
        _row_by_source={str(Path(r.get("source","")).resolve()):r for r in rows if r.get("source")}
        if _managed_blind:
            try:
                from blind_validation_registry import update_machine
                update_machine(
                    {
                        key:{
                            "status":_row_by_source.get(key,{}).get("status","UNKNOWN"),
                            "output":_row_by_source.get(key,{}).get("output",""),
                        }
                        for key in _managed_blind
                    },
                    _asmr_root,
                )
            except Exception as e:
                # The pre-processing HOLD is already durable.  If this metadata
                # update fails, publishing remains blocked rather than failing open.
                log(f"盲测 registry 机器结果更新失败（发布仍保持 HOLD）: {type(e).__name__}: {e}")
        _stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        _blind_path=base/f"blind_first_seen_{_stamp}.json"
        _blind_items=[]
        for _key in sorted(first_seen_sources):
            _item=dict(first_seen_frozen[_key])
            _row=_row_by_source.get(_key,{})
            _item["machine_status"]=_row.get("status","UNKNOWN")
            _item["machine_output"]=_row.get("output","")
            _item["frozen_before_processing"]=True
            _item["publication"]="HOLD_UNTIL_HUMAN_REVIEW"
            _item["registry_path"]=(
                str(blind_registry_path) if blind_registry_path is not None else ""
            )
            _blind_items.append(_item)
        _blind_payload={
            "schema":"asmr_blind_first_seen_v1",
            "frozen_utc":_stamp,
            "policy_fingerprint":_standard_pipeline_fingerprint() if mode=="standard" else "",
            "mode":mode,
            "count":len(_blind_items),
            "items":_blind_items,
        }
        _blind_path.write_text(
            json.dumps(_blind_payload,ensure_ascii=False,indent=2),
            encoding="utf-8",
        )
        log(f"盲测冻结记录: {_blind_path}")
    if mode=="standard":
        try:
            if any(Path(src).resolve().is_relative_to(_asmr_root) for src,_ in pairs):
                from final_products_view import refresh_final_products_view
                _view=refresh_final_products_view(_asmr_root)
                log(
                    "中央成品视图已刷新: "
                    f"{_view['manifest_count']} 条 "
                    f"(standard={_view['standard_count']}, special={_view['special_count']})"
                )
        except Exception as e:
            # Publishing the convenience view must never invalidate a completed
            # source-local batch.  Staging keeps the old view intact on failure.
            log(f"中央成品视图刷新失败，保留旧视图: {type(e).__name__}: {e}")
    log(f"批处理完成：成功 {ok}，整轨丢弃 {rejected}，失败 {fail}。")
    log(f"汇总：{summary}")
    # The ASMR-SED model is intentionally persistent only within one batch:
    # reuse its expensive Python/checkpoint/CUDA warm-up across files, then
    # release the worker/GPU memory before returning to the GUI or CLI.
    try:
        from asmr_sed_gate_bridge import shutdown_sed_server
        shutdown_sed_server(log)
    except Exception as e:
        log(f"ASMR-SED worker 释放提示: {type(e).__name__}: {e}")
    return ok,rejected,fail


def gui(initial_paths=None):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    root=tk.Tk()
    root.title("ASMR 批处理")
    root.geometry("820x640")
    root.minsize(720,540)
    paths=[]
    for _p in (initial_paths or []):
        try:
            _resolved=str(Path(_p).expanduser().resolve())
        except Exception:
            _resolved=str(_p)
        if _resolved not in paths:
            paths.append(_resolved)

    top=tk.Frame(root);top.pack(fill="x",padx=10)
    info_var=tk.StringVar()
    info=tk.Label(top,textvariable=info_var,anchor="w",justify="left",wraplength=780)
    info.pack(fill="x",pady=(0,8))

    mode_frame=tk.LabelFrame(root,text="处理模式")
    mode_frame.pack(fill="x",padx=10,pady=(0,8))
    mode_var=tk.StringVar(value="nextgen")
    tk.Radiobutton(
        mode_frame,text="标准 v3/v4（推荐）：目标二审 + 安静/不连续/密集语言 + 大人声边界",
        variable=mode_var,value="standard"
    ).pack(anchor="w",padx=8,pady=(5,1))
    tk.Radiobutton(
        mode_frame,text="激进目标净化（宽目标族）：目标 gate + 尽量删说话/安静/长非目标段",
        variable=mode_var,value="aggressive"
    ).pack(anchor="w",padx=8,pady=(1,1))
    tk.Radiobutton(
        mode_frame,text="NextGen 连续好段：个人偏好时序评分 + 全局 DP + 单次渲染（新架构）",
        variable=mode_var,value="nextgen"
    ).pack(anchor="w",padx=8,pady=(1,5))

    format_frame=tk.Frame(mode_frame)
    format_frame.pack(anchor="w",padx=8,pady=(0,5))
    tk.Label(format_frame,text="NextGen 输出格式:").pack(side="left")
    format_var=tk.StringVar(value="flac")
    tk.OptionMenu(format_frame,format_var,"flac","wav","m4a","mp3").pack(side="left",padx=(6,0))

    precise_var=tk.BooleanVar(value=False)
    precise_check=tk.Checkbutton(
        mode_frame,
        text="NextGen 精确强化（更慢）：启用 guarded FULL_DELETE 守门删除",
        variable=precise_var,
    )
    precise_check.pack(anchor="w",padx=8,pady=(0,1))
    tk.Label(
        mode_frame,
        text="首次使用需主动安装可选精确模型包（约 344MB）；缺失时自动回退默认 NextGen，不会隐式下载。",
        anchor="w", justify="left",
    ).pack(anchor="w",padx=28,pady=(0,5))

    def update_mode_info(*_):
        if mode_var.get()=="nextgen":
            precise_check.config(state="normal")
            info_var.set(
                "NextGen：不再从‘哪些该删’出发，而是一次提取预训练 M2D 音频特征，按你的历史裁决做个人偏好评分，"
                "结合 2/6/12 秒局部时序与 60 秒上下文，再用全局 DP 主动寻找值得保留的连续好段。"
                "最终直接从原始音频一次渲染，避免旧版多轮 ASR→剪辑→再 ASR 的重复工作；不会覆盖源文件。"
            )
        elif mode_var.get()=="aggressive":
            precise_check.config(state="disabled")
            info_var.set(
                "激进目标净化（宽目标族）：先用 CLAP + 必要时 ASMR-SED 做整轨目标 gate。它能拒绝炭酸/耳搔等部分 hard-negative，"
                "但目标族仍包含部分油声、湿口腔声等，并不等于“只保留舔耳”。通过 gate 后尽量删掉所有可靠真实说话，包括短句/短词；"
                "4 秒窗扫描近静音，连续约 8 秒即进入删除候选；长时间无实质目标内容按更严格阈值处理。相邻讲话先合并，"
                "所有候选寻找自然边界并使用最高 650ms qsin crossfade，再反复整轨复查说话直到收敛。输出 *_aggressive_trimmed.flac。"
            )
        else:
            precise_check.config(state="disabled")
            info_var.set(
                "标准 v3/v4：先做内容无关的持续安静、Auditok 确认不连续和密集真实语言清理；"
                "剪辑结束后用 CLAP 做保守目标内容二审。随后用 VoiceCLAP/vocal-burst 做廉价人声筛查，"
                "仅可疑轨进入 x3c + YAMNet 独立确认。12/24 以上可整轨拒绝；6–11/24 自动升级 2 秒 dense 扫描，"
                "可救则用自然边界 + qsin crossfade 清理，过度碎片化则整轨拒绝，不确定则保留并标记复核。"
                "YAMNet/RMS 会先预筛，x3c 每批 2 窗口以减少 GPU 开销。新文件在处理前自动冻结为盲测候选，"
                "人工裁决前不会作为调参依据。输出 *_trimmed.flac，源文件永不覆盖。"
            )
    mode_var.trace_add("write",update_mode_info)
    update_mode_info()

    listbox=tk.Listbox(root,selectmode=tk.EXTENDED)
    listbox.pack(fill="both",expand=True,padx=10,pady=5)
    for _p in paths:
        listbox.insert("end",_p)

    btns=tk.Frame(root);btns.pack(fill="x",padx=10,pady=4)
    def add_files():
        fs=filedialog.askopenfilenames(title="选择音频",filetypes=[("音频","*.wav *.flac *.mp3 *.m4a *.aac *.ogg *.opus *.wma"),("所有文件","*.*")])
        for x in fs:
            if x not in paths: paths.append(x);listbox.insert("end",x)
    def add_folder():
        p=filedialog.askdirectory(title="选择包含音频的文件夹")
        if p and p not in paths: paths.append(p);listbox.insert("end",p)
    def scan_new():
        start_dir=str(Path(os.environ.get("ASMR_LIBRARY_ROOT",str(Path.home()))).expanduser())
        folder=filedialog.askdirectory(title="扫描未处理的新音频",initialdir=start_dir)
        if not folder:
            return
        try:
            _pairs=collect_inputs([folder])
            _first,_=_freeze_first_seen_inputs(_pairs,mode_var.get())
            added=0
            for x in sorted(_first):
                if x not in paths:
                    paths.append(x);listbox.insert("end",x);added+=1
            if added:
                info_var.set(
                    f"扫描到 {added} 条首次处理音频，已加入列表。"
                    "它们会在处理前冻结为盲测候选，人工裁决前禁止用于调参。"
                )
            else:
                info_var.set("没有发现未处理的新音频；现有原始音频都已有对应 report。")
        except Exception as e:
            messagebox.showerror("扫描新增失败",str(e))
    def review_blind():
        try:
            import blind_validation_registry as bvr
            blind_root=Path(os.environ.get("ASMR_LIBRARY_ROOT",str(Path.home()))).expanduser()
            items=bvr.review_items(blind_root)
        except Exception as e:
            messagebox.showerror("读取盲测队列失败",str(e))
            return

        win=tk.Toplevel(root)
        win.title("首次新文件盲测裁决")
        win.geometry("980x570")
        win.minsize(820,480)

        head=tk.StringVar()
        tk.Label(
            win,textvariable=head,anchor="w",justify="left",wraplength=940
        ).pack(fill="x",padx=10,pady=(10,6))

        review_list=tk.Listbox(win,selectmode=tk.SINGLE)
        review_list.pack(fill="both",expand=True,padx=10,pady=4)

        detail=tk.StringVar()
        tk.Label(
            win,textvariable=detail,anchor="w",justify="left",wraplength=940
        ).pack(fill="x",padx=10,pady=6)

        def reload_items(select_first=True):
            nonlocal items
            try:
                items=bvr.review_items(blind_root)
            except Exception as e:
                messagebox.showerror("刷新盲测队列失败",str(e),parent=win)
                return
            review_list.delete(0,"end")
            for item in items:
                src=Path(item.get("source",""))
                machine=item.get("machine_status") or "尚未处理"
                review_list.insert(
                    "end",f"[{machine}] {src.parent.name} / {src.name}"
                )
            head.set(
                f"待人工裁决 {len(items)} 条。机器结果在人工裁决前不会进入中央最终成品目录，"
                "也禁止用于阈值校准。"
            )
            if items and select_first:
                review_list.selection_set(0)
                show_detail()
            elif not items:
                detail.set("当前没有待裁决的首次新文件。")

        def selected_item():
            sel=review_list.curselection()
            if not sel:
                return None
            i=int(sel[0])
            return items[i] if 0<=i<len(items) else None

        def show_detail(_event=None):
            item=selected_item()
            if not item:
                detail.set("")
                return
            detail.set(
                "机器判定: "+str(item.get("machine_status") or "尚未处理")
                +"\n机器成品: "+str(item.get("machine_output") or "无")
                +"\n原始文件: "+str(item.get("source") or "")
                +"\n冻结时间: "+str(item.get("frozen_utc") or "")
            )

        def play_path(kind):
            item=selected_item()
            if not item:
                messagebox.showinfo("提示","先选择一条待裁决记录。",parent=win)
                return
            raw=(item.get("machine_output") if kind=="machine"
                 else item.get("source"))
            p=Path(raw or "")
            if not p.is_file():
                label="机器成品" if kind=="machine" else "原始文件"
                messagebox.showwarning(
                    "无法播放",f"{label}不存在：\n{p}",parent=win
                )
                return
            try:
                os.startfile(str(p))
            except Exception as e:
                messagebox.showerror("打开失败",str(e),parent=win)

        def apply_verdict(verdict):
            item=selected_item()
            if not item:
                messagebox.showinfo("提示","先选择一条待裁决记录。",parent=win)
                return
            source=item.get("source","")
            try:
                bvr.mark_human(source,verdict,blind_root)
                # Refresh transactionally after every human decision.  KEEP
                # may publish an already-closed machine OK product; DELETE /
                # PARTIAL also guarantee an accidentally stale link disappears.
                from final_products_view import refresh_final_products_view
                refresh_final_products_view(blind_root)
            except Exception as e:
                messagebox.showerror("保存裁决失败",str(e),parent=win)
                return
            reload_items()
            info_var.set(
                f"盲测裁决已记录: {verdict} | {Path(source).name}。"
                "中央最终成品目录已刷新。"
            )

        review_list.bind("<<ListboxSelect>>",show_detail)
        actions=tk.Frame(win); actions.pack(fill="x",padx=10,pady=(4,10))
        tk.Button(
            actions,text="播放机器成品",command=lambda:play_path("machine"),width=14
        ).pack(side="left",padx=3)
        tk.Button(
            actions,text="播放原音",command=lambda:play_path("source"),width=12
        ).pack(side="left",padx=3)
        tk.Button(
            actions,text="KEEP 保留",command=lambda:apply_verdict("KEEP"),width=12
        ).pack(side="right",padx=3)
        tk.Button(
            actions,text="DELETE 丢弃",command=lambda:apply_verdict("DELETE"),width=12
        ).pack(side="right",padx=3)
        tk.Button(
            actions,text="PARTIAL 部分保留",command=lambda:apply_verdict("PARTIAL"),width=16
        ).pack(side="right",padx=3)

        reload_items()

    def remove_sel():
        idx=list(listbox.curselection())
        for i in reversed(idx):
            listbox.delete(i);paths.pop(i)
    def clear():
        paths.clear();listbox.delete(0,"end")
    tk.Button(btns,text="添加音频",command=add_files,width=12).pack(side="left",padx=3)
    tk.Button(btns,text="添加文件夹",command=add_folder,width=12).pack(side="left",padx=3)
    tk.Button(btns,text="扫描新增",command=scan_new,width=12).pack(side="left",padx=3)
    tk.Button(btns,text="盲测待裁决",command=review_blind,width=12).pack(side="left",padx=3)
    tk.Button(btns,text="移除选中",command=remove_sel,width=12).pack(side="left",padx=3)
    tk.Button(btns,text="清空",command=clear,width=10).pack(side="left",padx=3)

    logbox=tk.Text(root,height=10)
    logbox.pack(fill="x",padx=10,pady=5)
    def log(msg):
        def u():
            logbox.insert("end",str(msg)+"\n");logbox.see("end")
        root.after(0,u)

    bottom=tk.Frame(root);bottom.pack(fill="x",padx=10,pady=8)
    start_btn=tk.Button(bottom,text="开始批处理",height=2)
    start_btn.pack(side="right")
    status=tk.Label(bottom,text="就绪",anchor="w")
    status.pack(side="left",fill="x",expand=True)

    def start():
        if not paths:
            messagebox.showinfo("提示","先添加音频或文件夹。");return
        start_btn.config(state="disabled");status.config(text="处理中…")
        def worker():
            try:
                selected_mode=mode_var.get()
                ok,rejected,fail=batch(
                    list(paths),log,mode=selected_mode,
                    output_format=format_var.get(),
                    nextgen_precise=bool(
                        precise_var.get() and selected_mode=="nextgen"
                    ),
                )
                label={"standard":"标准","aggressive":"激进","nextgen":"NextGen"}.get(selected_mode,selected_mode)
                root.after(0,lambda: messagebox.showinfo(
                    "完成",
                    f"{label}模式处理完成：成功 {ok}，整轨拒绝/跳过 {rejected}，失败 {fail}。\n"
                    "输出在各源目录的 _ASMR_processed 文件夹。"
                ))
            except Exception as e:
                log(traceback.format_exc())
                root.after(0,lambda: messagebox.showerror("错误",str(e)))
            finally:
                root.after(0,lambda:(start_btn.config(state="normal"),status.config(text="就绪")))
        threading.Thread(target=worker,daemon=True).start()
    start_btn.config(command=start)
    root.mainloop()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("paths",nargs="*")
    ap.add_argument("--gui",action="store_true")
    ap.add_argument("--mode",choices=("standard","aggressive","nextgen"),default="nextgen")
    ap.add_argument("--format",choices=("flac","wav","m4a","mp3"),default="flac")
    ap.add_argument(
        "--nextgen-precise", action="store_true",
        help="Enable guarded FULL_DELETE precise enhancement in NextGen mode.",
    )
    args=ap.parse_args()
    if args.gui or not args.paths:
        gui(args.paths)
    else:
        batch(
            args.paths, mode=args.mode, output_format=args.format,
            nextgen_precise=bool(args.nextgen_precise),
        )

if __name__=="__main__":
    main()
