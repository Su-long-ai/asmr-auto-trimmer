from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/"runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0,str(RUNTIME))

import asmr_post_audit as auditmod
import asmr_batch_trim as batchmod


class LongTrackFastPathTests(unittest.TestCase):
    def test_long_track_join_context_is_bounded_to_decision_horizon(self):
        self.assertLessEqual(auditmod.JOIN_VERIFY_CONTEXT_S,8.0)
        self.assertGreaterEqual(
            auditmod.JOIN_VERIFY_CONTEXT_S,
            auditmod.STD_DENSE_CONTIG_SPAN+auditmod.WORD_GAP,
        )
        self.assertLessEqual(auditmod.JOIN_VERIFY_MAX_WINDOW_S,32.0)

    def test_final_cleanup_uses_proxy_budget_only_for_long_tracks(self):
        self.assertEqual(batchmod.FINAL_STANDARD_CLEANUP_MAX_PASSES,3)
        self.assertGreaterEqual(batchmod.FINAL_STANDARD_CLEANUP_LONG_PROXY_MAX_PASSES,6)
        self.assertTrue(batchmod.FINAL_STANDARD_CLEANUP_LONG_PROXY_ENABLED)
        self.assertFalse(batchmod.FINAL_STANDARD_CLEANUP_LONG_SINGLE_PASS_ENABLED)

    def test_long_cleanup_dispatches_to_proxy_by_default(self):
        sentinel={"engine":"sentinel_proxy","converged":True}
        with (
            patch.object(batchmod,"probe",return_value=(2000.0,48000,2)),
            patch.object(batchmod,"FINAL_STANDARD_CLEANUP_LONG_SINGLE_PASS_ENABLED",False),
            patch.object(batchmod,"FINAL_STANDARD_CLEANUP_LONG_PROXY_ENABLED",True),
            patch.object(batchmod,"_converge_final_standard_cleanup_proxy",
                         return_value=sentinel) as proxy,
        ):
            got=batchmod.converge_final_standard_cleanup(Path("dummy.wav"))
        self.assertIs(got,sentinel)
        proxy.assert_called_once()

    def test_cleanup_proxy_maps_multi_pass_timeline_back_to_source(self):
        segs=[[0.0,100.0]]
        merged,keep=batchmod._cleanup_keep_intervals(100.0,[[10.0,20.0],[40.0,50.0]])
        self.assertEqual(merged,[[10.0,20.0],[40.0,50.0]])
        segs=batchmod._proxy_keep_to_source_segments(segs,keep)
        self.assertEqual(segs,[[0.0,10.0],[20.0,40.0],[50.0,100.0]])

        # Current proxy is now 80 s. Removing 15-25 s must map across the
        # original [20,40] interval and into [50,100].
        merged2,keep2=batchmod._cleanup_keep_intervals(80.0,[[15.0,25.0]])
        segs2=batchmod._proxy_keep_to_source_segments(segs,keep2)
        cuts=batchmod._source_cuts_from_keep_segments(100.0,segs2)
        self.assertEqual(cuts,[[10.0,20.0],[25.0,35.0],[40.0,50.0]])

    def test_dispatches_long_track_to_fast_path(self):
        auditor=auditmod.PostAuditor.__new__(auditmod.PostAuditor)
        auditor.log=lambda *args,**kwargs: None
        auditor._audit_long_standard_single_render=lambda path: {"sentinel":"long"}
        with patch.object(auditmod,"probe",return_value=(1500.0,48000,2)):
            got=auditor.audit_fast_standard_converge(Path("dummy.wav"))
        self.assertEqual(got,{"sentinel":"long"})

    def _fake_auditor(self):
        auditor=auditmod.PostAuditor.__new__(auditmod.PostAuditor)
        auditor.log=lambda *args,**kwargs: None
        auditor.analyze=lambda path,*args,**kwargs: {
            "candidates":[{"start":10.0,"end":20.0}],
            "base_candidates":[{"start":10.0,"end":20.0}],
            "verification_checks":[{"primary":True}],
        }
        auditor.analyze_secondary_vad_residual=lambda path,*args,**kwargs: {
            "engine":"secondary",
            "candidates":[{"start":30.0,"end":35.0}],
            "base_candidates":[{"start":30.0,"end":35.0}],
            "verification_checks":[{"secondary":True}],
        }
        auditor._decode16_cached=lambda path: np.zeros(32,dtype=np.float32)
        return auditor

    def test_dual_discovery_renders_once_then_checks_joins(self):
        auditor=self._fake_auditor()
        join_calls=[]
        auditor.converge_joins=lambda path,cuts,duration,max_rounds=3: (
            join_calls.append((cuts,duration,max_rounds))
            or {"converged":True,"removed_seconds":0.25,"rounds":[]}
        )
        render_calls=[]
        def fake_run(cmd,**kwargs):
            render_calls.append(cmd)
            Path(cmd[-1]).write_bytes(b"fakewav")
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"long.wav"; path.write_bytes(b"original")
            with (
                patch.object(auditmod,"LONG_TRACK_PARALLEL_DISCOVERY",False),
                patch.object(auditmod,"probe",return_value=(2000.0,48000,2)),
                patch.object(auditmod,"natural_cut",
                    side_effect=lambda audio,a,b:(a,b,{"fake":True})),
                patch.object(auditmod,"run_hidden",side_effect=fake_run),
            ):
                got=auditor._audit_long_standard_single_render(path)

        self.assertTrue(got["long_track_fast"])
        self.assertEqual(got["cuts"],[[10.0,20.0],[30.0,35.0]])
        self.assertEqual(len(render_calls),1)
        self.assertEqual(len(join_calls),1)
        self.assertEqual(got["speech_removed_seconds"],15.0)
        self.assertEqual(got["removed_seconds"],15.25)
        self.assertEqual(got["extra_fulltrack_passes"],0)

    def test_no_candidates_never_renders(self):
        auditor=self._fake_auditor()
        auditor.analyze=lambda path,*a,**k: {
            "candidates":[],"base_candidates":[],"verification_checks":[]
        }
        auditor.analyze_secondary_vad_residual=lambda path,*a,**k: {
            "engine":"secondary","candidates":[],
            "base_candidates":[],"verification_checks":[],
        }
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"long.wav"; path.write_bytes(b"original")
            with (
                patch.object(auditmod,"LONG_TRACK_PARALLEL_DISCOVERY",False),
                patch.object(auditmod,"probe",return_value=(2000.0,48000,2)),
                patch.object(auditmod,"run_hidden") as run_hidden,
            ):
                got=auditor._audit_long_standard_single_render(path)
        self.assertTrue(got["converged"])
        self.assertFalse(got["applied"])
        run_hidden.assert_not_called()

    def test_join_verification_batches_windows_when_clean(self):
        auditor=auditmod.PostAuditor.__new__(auditmod.PostAuditor)
        auditor.log=lambda *args,**kwargs: None
        calls=[]

        class EmptyBatched:
            def transcribe(self,audio,*args,**kwargs):
                calls.append(kwargs)
                return iter(()), object()

        auditor._get_verify_batched=lambda: EmptyBatched()
        auditor._decode16_cached=lambda path: np.zeros(90*auditmod.SR,dtype=np.float32)

        with patch.object(auditmod,"probe",return_value=(90.0,48000,2)):
            got=auditor.converge_joins(
                Path("dummy.wav"),[[10.0,20.0]],source_duration_before=100.0,
                max_rounds=3,
            )
        self.assertTrue(got["converged"])
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0]["batch_size"],8)
        self.assertTrue(calls[0]["clip_timestamps"])
        self.assertTrue(all(
            float(x["end"])-float(x["start"])<=29.5+1e-6
            for x in calls[0]["clip_timestamps"]
        ))

    def test_parallel_base_discovery_keeps_small_verification_sequential(self):
        auditor=auditmod.PostAuditor.__new__(auditmod.PostAuditor)
        auditor.log=lambda *args,**kwargs: None
        events=[]
        def primary(path,verify_candidates=True):
            self.assertFalse(verify_candidates)
            events.append(("primary_start",time.perf_counter()))
            time.sleep(0.12)
            events.append(("primary_end",time.perf_counter()))
            return {"base_candidates":[{"start":10.0,"end":20.0}],
                    "candidates":[],"verification_checks":[]}
        def secondary(path,verify_candidates=True,*args,**kwargs):
            self.assertFalse(verify_candidates)
            events.append(("secondary_start",time.perf_counter()))
            time.sleep(0.12)
            events.append(("secondary_end",time.perf_counter()))
            return {"base_candidates":[{"start":30.0,"end":35.0}],
                    "candidates":[],"verification_checks":[]}
        verify_active=[0]
        def verify(path,candidates,allow_short=False):
            self.assertEqual(verify_active[0],0)
            verify_active[0]+=1
            events.append(("verify_short" if allow_short else "verify_primary",time.perf_counter()))
            time.sleep(0.02)
            verify_active[0]-=1
            return candidates,[{"allow_short":allow_short}]
        auditor.analyze=primary
        auditor.analyze_secondary_vad_residual=secondary
        auditor._verify_candidates=verify
        auditor._decode16_cached=lambda path: np.zeros(32,dtype=np.float32)
        auditor.converge_joins=lambda *a,**k: {"converged":True,"removed_seconds":0.0,"rounds":[]}
        def fake_run(cmd,**kwargs):
            Path(cmd[-1]).write_bytes(b"fakewav")
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"long.wav"; path.write_bytes(b"original")
            t0=time.perf_counter()
            with (
                patch.object(auditmod,"LONG_TRACK_PARALLEL_DISCOVERY",True),
                patch.object(auditmod,"LONG_TRACK_RESIDUAL_BACKEND","cpu_int8"),
                patch.object(auditmod,"probe",return_value=(2000.0,48000,2)),
                patch.object(auditmod,"natural_cut",
                    side_effect=lambda audio,a,b:(a,b,{"fake":True})),
                patch.object(auditmod,"run_hidden",side_effect=fake_run),
            ):
                got=auditor._audit_long_standard_single_render(path)
            elapsed=time.perf_counter()-t0

        # Two 120 ms proposal scans overlap; two 20 ms verifications remain serial.
        self.assertLess(elapsed,0.23)
        self.assertTrue(got["timing_seconds"]["parallel_discovery"])
        names=[x[0] for x in events]
        self.assertLess(names.index("primary_start"),names.index("primary_end"))
        self.assertLess(names.index("secondary_start"),names.index("secondary_end"))
        self.assertLess(names.index("primary_end"),names.index("verify_primary"))
        self.assertLess(names.index("secondary_end"),names.index("verify_primary"))
        self.assertLess(names.index("verify_primary"),names.index("verify_short"))


if __name__=="__main__":
    unittest.main()
