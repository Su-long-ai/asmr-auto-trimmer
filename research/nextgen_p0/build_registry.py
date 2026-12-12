from __future__ import annotations
import json
from pathlib import Path

ROOT=Path(r"D:\ASMR\_CURRENT_ASMR_PROJECT")
REPO=ROOT/"release"/"asmr-auto-trimmer-v070-candidate"
META=ROOT/"metadata"

def load(p):return json.loads(Path(p).read_text(encoding="utf-8"))

prod=load(META/"CURRENT_PRODUCTION_RANKER.json")
v7=load(META/"v7_all_current_human_truth_replay_v1.json")
m2d=load(REPO/"research"/"nextgen_p1"/"generated"/"m2d_oof_v1.json")
fusion=load(REPO/"research"/"nextgen_p1"/"generated"/"fusion_oof_v1.json")
stack=load(REPO/"research"/"nextgen_p1"/"generated"/"stack_oof_v1.json")
nested=load(REPO/"research"/"nextgen_p1"/"generated"/"nested_m2d_tune_v1.json")
manifest=load(REPO/"research"/"nextgen_p0"/"generated"/"benchmark_manifest.json")

out={
 "schema":"asmr_nextgen_baseline_registry_v1",
 "primary_benchmark":{
   "authority":"P0_CANONICAL_ALBUM_GROUP_CV",
   "raw_labels":manifest["raw_label_rows"],
   "sources":manifest["source_count"],
   "groups":manifest["group_count"],
   "supervised_s":manifest["primary_total_s"],
   "keep_s":manifest["primary_keep_s"],
   "delete_s":manifest["primary_delete_s"],
 },
 "historical_not_directly_comparable":{
   "current_production_pointer":{
     "version":prod["production_version"],
     "release_version":prod["release_version"],
     "validation":prod["validation"],
     "note":"Historical product validation; different subsets/authority. Reference only."
   },
   "v7_replay":{
     "all":v7["all"],
     "post_freeze":v7["post_freeze"],
     "note":"Historical row-count replay, not the P0 canonical duration-weighted benchmark."
   }
 },
 "p0_comparable_research":{
   "m2d_logistic":{
     **m2d["models"]["logistic"],
     "authority":"5-fold album OOF, duration-weighted"
   },
   "m2d_pairwise":{
     **m2d["models"]["pairwise"],
     "authority":"5-fold album OOF, duration-weighted"
   },
   "m2d_acoustic_catboost":{
     **fusion["models"]["fusion_catboost"],
     "authority":"5-fold album OOF, duration-weighted"
   },
   "blend_nested_keep092":{
     **{k:v for k,v in stack["nested"]["prob_keep0.92"].items() if k!="choices"},
     "authority":"nested meta-selection over OOF base predictions"
   },
   "m2d_nested_tune_keep092":{
     **nested["summary"]["keep0.92"],
     "authority":"nested album-group hyperparameter selection"
   }
 }
}
dest=REPO/"research"/"nextgen_p0"/"generated"/"baseline_registry.json"
dest.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(out,ensure_ascii=False,indent=2))
