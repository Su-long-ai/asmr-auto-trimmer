from __future__ import annotations
import os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]/"runtime"
sys.path.insert(0,str(ROOT))
from asmr_batch_trim import collect_inputs

class GeneratedInputScanTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/"album";self.root.mkdir()
    def media(self,rel):
        p=self.root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b"test")
        return p.resolve()
    def scan(self,out="",paths=None):
        with patch.dict(os.environ,{"ASMR_OUTPUT_ROOT":str(out)},clear=False):
            return {f for f,_ in collect_inputs(paths or [str(self.root)])}
    def test_known_trial_products_and_legacy_suffixes(self):
        raw={self.media("track.wav"),self.media("disc2/original.flac")}
        for rel in ("_ASMR_local_trial_121833e/trial.flac","disc2/_asmr_LOCAL_TRIAL_scanfix1/sub/known.wav","_ASMR_processed/legacy.wav","product_NExTGen.FLAC","product_nextgen_merged.flac","disc2/legacy_trimmed.mp3","disc2/legacy_aggressive_trimmed.wav"):
            self.media(rel)
        self.assertEqual(self.scan(),raw)
    def test_nested_actual_output_does_not_filter_unrelated_siblings(self):
        raw={self.media("track.wav"),self.media("other/results/raw.flac"),self.media("results-old/another.wav")}
        out=self.root/"results";self.media("results/plain.wav");self.media("results/sub/no_suffix.flac")
        self.assertEqual(self.scan(out),raw)
    def test_output_equal_to_input_or_external_does_not_hide_sources(self):
        raw={self.media("track.wav"),self.media("sub/original.flac")};self.media("track_nextgen.flac")
        self.assertEqual(self.scan(self.root),raw)
        self.assertEqual(self.scan(self.root.parent),raw)
        self.assertEqual(self.scan(self.root.parent/"outside"),raw)
    def test_explicit_single_product_is_allowed_even_in_output_tree(self):
        f=self.media("_ASMR_local_trial_121833e/track_nextgen.flac")
        self.assertEqual(self.scan(f.parent,[str(f)]),{f})
        self.assertEqual(self.scan(f.parent,[str(self.root),str(f)]),{f})
    def test_custom_output_is_relative_to_each_selected_folder(self):
        raw=self.media("source.wav");product=self.media("custom/sub/plain.flac")
        with patch.dict(os.environ,{"ASMR_OUTPUT_ROOT":str(self.root/"custom")},clear=False):
            pairs=collect_inputs([str(self.root),str(product)])
        self.assertEqual({f for f,_ in pairs},{raw,product})

if __name__=="__main__":unittest.main()
