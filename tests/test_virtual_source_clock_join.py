"""Real-source/proxy clock seam regression; no audio fixtures persisted."""
from __future__ import annotations
from pathlib import Path
import copy
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT/"runtime") not in sys.path:sys.path.insert(0,str(ROOT/"runtime"))
import asmr_batch_trim as batch
from nextgen_atst_shadow import _internal_windows,maybe_apply_guarded_full_delete_candidate
from virtual_timeline import apply_keep_crossfade,chained_filter

SR=16000
# Both non-zero *original* source offsets, with a large intentionally rejected gap.
KEEP=[[12.5,16.5],[51.0,55.0]]
FADE=.5
CROP=[[3.25,4.25]]

def synthetic():
    # A removed candidate has no right to import the gap sentinel.
    x=np.zeros((60*SR,2),dtype=np.int16)
    x[int(12.5*SR):int(16.5*SR),0]=16384
    x[51*SR:55*SR,1]=8192
    x[int(16.5*SR):51*SR,:]=24576
    return x

def mac(x):
    return x.astype(np.float32)/32768.

def ffmpeg_proxy(src,graph,channels=2):
    fp=src.with_suffix(".filter")
    fp.write_text(";\n".join(graph),encoding="utf-8")
    args=["ffmpeg","-v","error","-i",str(src),"-filter_complex_script",str(fp),"-map","[out]",
          "-c:a","pcm_f32le","-f","f32le","pipe:1"]
    result=subprocess.check_output(args,stderr=subprocess.PIPE,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),timeout=20)
    return np.frombuffer(result,dtype="<f4").reshape(-1,channels)

class SourceClockJoinTests(unittest.TestCase):
    def test_nonadjacent_source_fragments_never_bounding_box_join(self):
        # The actual Standard legacy mapper receives a no-fade concatenation.
        # [3.75, 4.25] straddles that proxy join, but source gap is 34.5s.
        intervals=batch._proxy_keep_to_source_segments(KEEP,[[3.75,4.25]])
        self.assertEqual(intervals,[[16.25,16.5],[51.,51.25]])
        self.assertAlmostEqual(sum(b-a for a,b in intervals),.5)
        self.assertEqual(batch._source_cuts_from_keep_segments(60,intervals),
                         [[0.,16.25],[16.5,51.0],[51.25,60.]])
        y=synthetic()[:,0]
        proxy=batch._proxy_audio_keep(y,KEEP)
        got=batch._proxy_audio_keep(proxy,[[3.75,4.25]])
        expected=batch._proxy_audio_keep(y,intervals)
        self.assertTrue(np.array_equal(got,expected))

    def test_fractional_source_boundaries_agree_with_actual_sample_slices(self):
        # Individually rounded source spans total exactly 8.0 seconds before
        # the third segment. Summing raw float durations would shift that join.
        sr=batch.SR_ANALYSIS
        src=[[(12*sr-.49)/sr,(16*sr+.49)/sr],
             [(20*sr-.49)/sr,(24*sr+.49)/sr],
             [(51*sr-.49)/sr,(55*sr+.49)/sr]]
        keep=[[7.75,8.25]]
        got=batch._proxy_keep_to_source_segments(src,keep)
        self.assertEqual(got,[[23.75,24.0],[51.0,51.25]])
        audio=np.arange(60*sr,dtype=np.float32)
        proxy=batch._proxy_audio_keep(audio,src)
        self.assertTrue(np.array_equal(batch._proxy_audio_keep(proxy,keep),
                                       batch._proxy_audio_keep(audio,got)))

    def test_faded_proxy_crop_with_two_channels_of_source_provenance(self):
        # Faded join begins at proxy 3.5s. Crop crosses fade and contains
        # both original contributors, no source time in their excluded gap.
        x=mac(synthetic())
        mixed=np.column_stack([apply_keep_crossfade(x[:,i],KEEP,SR,xfade=FADE) for i in (0,1)])
        observed=np.column_stack([apply_keep_crossfade(mixed[:,i],CROP,SR,xfade=FADE) for i in (0,1)])
        self.assertEqual(len(mixed),int(7.5*SR))
        self.assertEqual(len(observed),SR)
        self.assertTrue(np.all(observed[:SR//4,0]==.5))
        self.assertTrue(np.all(observed[:SR//4,1]==0))
        self.assertTrue(np.all(observed[3*SR//4:,0]==0))
        self.assertTrue(np.all(observed[3*SR//4:,1]==.25))
        # 16.25s and 51.25s are present together at proxy 3.75s.
        center=observed[SR//2]
        self.assertGreater(center[0],.35)
        self.assertGreater(center[1],.17)
        self.assertLess(float(np.max(observed)),.501)

    @unittest.skipUnless(shutil.which("ffmpeg"),"FFmpeg needed for production graph replay")
    def test_current_ffmpeg_graph_preserves_two_sided_fade_at_nonzero_source_offsets(self):
        production_fade=.65
        pcm=synthetic()
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"tagged_source.wav"
            with wave.open(str(src),"wb") as f:
                f.setnchannels(2);f.setsampwidth(2);f.setframerate(SR);f.writeframes(pcm.astype("<i2").tobytes())
            stages=[(KEEP,"source"),(CROP,"proxy")]
            actual=ffmpeg_proxy(src,chained_filter(stages))
        self.assertEqual(actual.shape,(SR,2))
        x=mac(pcm)
        mixed=np.column_stack([apply_keep_crossfade(x[:,i],KEEP,SR,xfade=production_fade) for i in (0,1)])
        reference=np.column_stack([apply_keep_crossfade(mixed[:,i],CROP,SR,xfade=production_fade) for i in (0,1)])
        # Default FFmpeg may execute acrossfade on s16 before converting pcm_f32le.
        self.assertLessEqual(float(np.max(np.abs(actual-reference))),1.5/32768.)
        self.assertGreater(actual[SR//2,0],.27)
        self.assertGreater(actual[SR//2,1],.20)
        self.assertTrue(np.all(actual[...,0]<=.501))

    @unittest.skipUnless(shutil.which("ffmpeg"),"FFmpeg needed for production graph replay")
    def test_nested_fades_keep_all_original_contributors(self):
        fade=.65
        k1=[[12.,16.],[28.,32.],[44.,48.],[60.,64.]]
        # First-stage fade A/B is at [3.35,4], and C/D at [10.05,10.70].
        # The second-stage join overlaps exactly those two mixed parts.
        k2=[[1.20,4.],[10.05,12.85]]
        tag=np.zeros((65*SR,4),dtype="<i2")
        for lane,(a,b) in enumerate(k1):
            tag[int(a*SR):int(b*SR),lane]=8192
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"four_source_tags.wav"
            with wave.open(str(src),"wb") as f:
                f.setnchannels(4);f.setsampwidth(2);f.setframerate(SR);f.writeframes(tag.tobytes())
            stages=[(k1,"source"),(k2,"proxy")]
            real=ffmpeg_proxy(src,chained_filter(stages),channels=4)
        x=mac(tag)
        first=np.column_stack([apply_keep_crossfade(x[:,i],k1,SR,xfade=fade) for i in range(4)])
        expected=np.column_stack([apply_keep_crossfade(first[:,i],k2,SR,xfade=fade) for i in range(4)])
        self.assertEqual(real.shape,(int(4.95*SR),4))
        self.assertLessEqual(float(np.max(np.abs(real-expected))),3.0/32768.)
        self.assertTrue(np.all(real[int(2.475*SR)]>.10))

    def test_nextgen_delete_actions_remain_source_absolute_before_any_render(self):
        k=[[12.5,38.5],[61.,87.]]
        coords=_internal_windows(k)
        self.assertEqual([[x["start_s"],x["end_s"]] for x in coords],
                         [[16.5,24.5],[24.5,32.5],[26.5,34.5],[65.,73.],[73.,81.],[75.,83.]])
        # Use different source regions to ensure a crop cannot turn them
        # into a single bounding-range delete after projected output adjacency.
        actions=[{"base_delete_source_s":[16.5,24.5]},{"base_delete_source_s":[65.,73.]}]
        plan=dict(keep=copy.deepcopy(k),duration_s=100.,
                  atst_partial_shadow=dict(status="OK",full_delete_actions=actions))
        result=maybe_apply_guarded_full_delete_candidate(plan,enabled=True)
        self.assertEqual(result["keep"],[[12.5,16.5],[24.5,38.5],[61.,65.],[73.,87.]])
        self.assertAlmostEqual(result["guarded_full_delete_candidate"]["removed_s"],16.)
        self.assertEqual(result["guarded_full_delete_candidate"]["rollback_keep"],k)
        self.assertEqual(result["guarded_full_delete_candidate"]["delete_intervals_source_s"],[[16.5,24.5],[65.,73.]])

if __name__=="__main__":unittest.main(verbosity=2)
