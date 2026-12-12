from __future__ import annotations
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MOD=ROOT/"research"/"nextgen_p0"
if str(MOD) not in sys.path:
    sys.path.insert(0,str(MOD))

from benchmark import Interval, canonicalize, evaluate, make_group_folds


def iv(source,group,a,b,label,when,label_id):
    return Interval(
        source=source,group=group,start=a,end=b,label=label,
        label_id=label_id,round="r",created_at_local=when,
        time_axis="ORIGINAL_SOURCE",primary_eligible=True,
    )


class BenchmarkTests(unittest.TestCase):
    def test_latest_verdict_wins_overlap(self):
        xs=[
            iv("s","g",0,10,"DELETE","2026-01-01T00:00:00+08:00","old"),
            iv("s","g",4,8,"KEEP","2026-01-02T00:00:00+08:00","new"),
        ]
        y=canonicalize(xs)
        self.assertEqual([(x.start,x.end,x.label) for x in y],[
            (0,4,"DELETE"),(4,8,"KEEP"),(8,10,"DELETE")
        ])

    def test_group_folds_never_split_album(self):
        xs=[]
        for gi in range(8):
            xs.append(iv(f"s{gi}",f"g{gi}",0,10,"KEEP","2026-01-01",str(gi)))
            xs.append(iv(f"s{gi}",f"g{gi}",10,20,"DELETE","2026-01-01",str(gi)))
        folds=make_group_folds(xs,5)
        self.assertEqual(set(folds),{f"g{i}" for i in range(8)})
        self.assertLessEqual(max(folds.values()),4)

    def test_duration_weighted_metrics(self):
        truth=[
            iv("s","g",0,10,"KEEP","2026-01-01","1"),
            iv("s","g",10,20,"DELETE","2026-01-01","2"),
        ]
        pred={"s":{"keep":[[0,8],[10,12]]}}
        m=evaluate(truth,pred)
        self.assertAlmostEqual(m["keep_recall"],.8)
        self.assertAlmostEqual(m["delete_recall"],.8)
        self.assertAlmostEqual(m["duration_weighted_accuracy"],.8)

    def test_cuts_prediction_form(self):
        truth=[iv("s","g",0,10,"DELETE","2026-01-01","1")]
        m=evaluate(truth,{"s":{"cuts":[[0,7]]}})
        self.assertAlmostEqual(m["delete_recall"],.7)


if __name__=="__main__":
    unittest.main()
