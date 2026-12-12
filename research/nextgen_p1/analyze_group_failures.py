from __future__ import annotations
import csv,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT=Path(r"D:\ASMR\_CURRENT_ASMR_PROJECT\release\asmr-auto-trimmer-v070-candidate")
WIN=ROOT/"research"/"nextgen_p1"/"generated"/"window_oof_v1.csv"
PAIR=ROOT/"research"/"nextgen_p1"/"generated"/"window_pairwise_oof_v1.npz"
REL=ROOT/"research"/"nextgen_p1"/"generated"/"relative_calibration_oof_v1.npz"

rows=list(csv.DictReader(WIN.open(encoding="utf-8-sig")))
y=np.asarray([int(r["y"]) for r in rows],int)
w=np.asarray([float(r["weight"]) for r in rows],float)
g=np.asarray([r["group"] for r in rows])
fold=np.asarray([int(r["fold"]) for r in rows],int)
models={
 "multi_lr":np.asarray([float(r["p_multi_lr"]) for r in rows]),
 "p2":np.asarray([float(r["p_p2"]) for r in rows]),
 "p6":np.asarray([float(r["p_p6"]) for r in rows]),
 "p12":np.asarray([float(r["p_p12"]) for r in rows]),
}
pair=np.load(PAIR,allow_pickle=False);rel=np.load(REL,allow_pickle=False)
models["pairwise"]=pair["p_pairwise_cal"]
models["relative_cat"]=rel["p_relative_cat"]

def met(ix,p,t=.5):
 yy=y[ix];ww=w[ix];pp=p[ix];q=pp>=t;k=yy==1;d=~k;ks=ww[k].sum();ds=ww[d].sum()
 out={"n":int(ix.sum()),"keep_s":float(ks),"delete_s":float(ds)}
 if ks and ds:
  out["auc"]=float(roc_auc_score(yy,pp,sample_weight=ww))
 else:out["auc"]=None
 out["accuracy"]=float((ww[k&q].sum()+ww[d&~q].sum())/(ks+ds))
 out["keep_recall"]=float(ww[k&q].sum()/ks) if ks else None
 out["delete_recall"]=float(ww[d&~q].sum()/ds) if ds else None
 out["p_keep_mean"]=float(np.average(pp[k],weights=ww[k])) if ks else None
 out["p_delete_mean"]=float(np.average(pp[d],weights=ww[d])) if ds else None
 return out

group_rows=[]
for gg in sorted(set(g.tolist())):
 ix=g==gg
 row={"group":gg,"fold":int(np.unique(fold[ix])[0]),"rows":int(ix.sum()),
      "keep_rows":int(y[ix].sum()),"delete_rows":int((1-y[ix]).sum())}
 for name,p in models.items():row[name]=met(ix,p)
 group_rows.append(row)

group_rows.sort(key=lambda r:(r["multi_lr"]["auc"] if r["multi_lr"]["auc"] is not None else 2.0))
out={"schema":"asmr_nextgen_group_failure_analysis_v1","groups":group_rows}
dest=ROOT/"research"/"nextgen_p1"/"generated"/"group_failure_analysis_v1.json"
dest.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
for r in group_rows:
 print(r["group"],"fold",r["fold"],"rows",r["rows"],
       "auc",None if r["multi_lr"]["auc"] is None else round(r["multi_lr"]["auc"],3),
       "keep",None if r["multi_lr"]["keep_recall"] is None else round(r["multi_lr"]["keep_recall"],3),
       "del",None if r["multi_lr"]["delete_recall"] is None else round(r["multi_lr"]["delete_recall"],3),
       "pk",None if r["multi_lr"]["p_keep_mean"] is None else round(r["multi_lr"]["p_keep_mean"],3),
       "pd",None if r["multi_lr"]["p_delete_mean"] is None else round(r["multi_lr"]["p_delete_mean"],3))
