from __future__ import annotations
import argparse,json,sys
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))
from benchmark import load_raw_intervals,canonicalize,load_predictions,evaluate

SLICE_RULES={
    "speech_contamination":[
        "speech","说话","人声","讲话","话太多","RIGHT_CHANNEL_SPEECH",
        "SPEECH_CONTAMINATION","speech_contamination",
    ],
    "stereo_channel_issue":[
        "声道","channel","stereo","STEREO_CHANNEL_ASYMMETRY",
        "opposed_channels","单侧",
    ],
    "kissing_conflict":[
        "亲吻","亲我","轻吻","kissing","kiss",
    ],
    "breath_or_air":[
        "呼气","呼吸","breath","air",
    ],
    "low_volume_or_quiet":[
        "声音小","太安静","安静","low_volume","quiet","too quiet",
    ],
    "discontinuous":[
        "断断续续","不连续","discontinuous","intermittent","fragment",
    ],
    "non_target":[
        "没内容","没有我要","不是我要","non_target","no target",
    ],
}

def row_text(r):
    fields=[
        r.get("user_reason"),r.get("note"),r.get("reason_code"),
        r.get("preference_dimension"),r.get("preference_detail"),
        r.get("reconfirmation_note"),
    ]
    fields.extend(r.get("reason_codes") or [])
    cp=r.get("channel_preference")
    if isinstance(cp,dict):fields.extend(map(str,cp.values()))
    return " | ".join(str(x) for x in fields if x not in (None,""))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--labels",type=Path,required=True)
    ap.add_argument("--predictions",type=Path,required=True)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()

    doc,raw=load_raw_intervals(args.labels)
    truth=[x for x in canonicalize(raw) if x.primary_eligible]
    rows={str(r.get("id")):r for r in doc.get("rows",[])}
    pred=load_predictions(args.predictions)

    slices=defaultdict(list)
    for iv in truth:
        r=rows.get(iv.label_id,{})
        txt=row_text(r).lower()
        for name,keys in SLICE_RULES.items():
            if any(str(k).lower() in txt for k in keys):
                slices[name].append(iv)
        if bool(r.get("hard_negative")):
            slices["explicit_hard_negative"].append(iv)
        score=r.get("candidate_score_before_verdict")
        if score is not None and float(score)>=.9:
            slices["high_confidence_candidate"].append(iv)

    report={
        "schema":"asmr_nextgen_p0_slice_eval_v1",
        "overall":evaluate(truth,pred,True),
        "slices":{},
    }
    for name,ivs in sorted(slices.items()):
        m=evaluate(ivs,pred,True)
        m["interval_count"]=len(ivs)
        m["label_rows"]=len({x.label_id for x in ivs})
        report["slices"][name]=m
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
