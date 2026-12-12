from __future__ import annotations
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/"runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0,str(RUNTIME))
import asmr_batch_trim as m


class FinalCleanupDispatchTests(unittest.TestCase):
    def _run_short(self,duration,edit_passes_until_clean):
        calls={"analyze":0,"apply":0}
        def analyze(path):
            calls["analyze"]+=1
            has_cut=calls["analyze"]<=edit_passes_until_clean
            return {
                "engine":"fake","duration":duration,
                "low_volume_candidates":[{"start":1.0,"end":2.0}] if has_cut else [],
                "absolute_quiet_shadow":{"extreme_candidates":[]},
                "discontinuous_activity_candidates":[],
            }
        def cuts(a):
            return [[1.0,2.0]] if a.get("low_volume_candidates") else []
        def apply(path,c):
            calls["apply"]+=1
            return {
                "applied":True,"reject_all":False,
                "source_duration_before":duration,
                "removed_seconds":1.0,
                "cuts":c,"output_duration":duration-calls["apply"],
            }
        with (
            patch.object(m,"probe",return_value=(duration,48000,2)),
            patch.object(m,"analyze_final_standard_cleanup",side_effect=analyze),
            patch.object(m,"_final_standard_cleanup_cuts",side_effect=cuts),
            patch.object(m,"_apply_final_standard_cleanup_cuts",side_effect=apply),
        ):
            result=m.converge_final_standard_cleanup(Path("dummy.wav"),auditor=None)
        return result,calls

    def test_short_track_three_edits_then_final_verify(self):
        r,c=self._run_short(600.0,3)
        self.assertTrue(r["converged"])
        self.assertEqual(c["apply"],3)
        self.assertEqual(c["analyze"],4)
        self.assertEqual(r["max_edit_passes"],3)

    def test_long_track_defaults_to_proxy_convergence(self):
        sentinel={"engine":"proxy","converged":True}
        with (
            patch.object(m,"probe",return_value=(3000.0,48000,2)),
            patch.object(m,"FINAL_STANDARD_CLEANUP_LONG_SINGLE_PASS_ENABLED",False),
            patch.object(m,"FINAL_STANDARD_CLEANUP_LONG_PROXY_ENABLED",True),
            patch.object(m,"_converge_final_standard_cleanup_proxy",
                         return_value=sentinel) as proxy,
        ):
            r=m.converge_final_standard_cleanup(Path("dummy.wav"),auditor=None)
        self.assertIs(r,sentinel)
        proxy.assert_called_once()

    def test_long_single_pass_remains_explicit_opt_in(self):
        sentinel={"engine":"single","converged":True}
        with (
            patch.object(m,"probe",return_value=(3000.0,48000,2)),
            patch.object(m,"FINAL_STANDARD_CLEANUP_LONG_SINGLE_PASS_ENABLED",True),
            patch.object(m,"_converge_final_standard_cleanup_single_pass",
                         return_value=sentinel) as single,
        ):
            r=m.converge_final_standard_cleanup(Path("dummy.wav"),auditor=None)
        self.assertIs(r,sentinel)
        single.assert_called_once()


if __name__=="__main__":
    unittest.main()
