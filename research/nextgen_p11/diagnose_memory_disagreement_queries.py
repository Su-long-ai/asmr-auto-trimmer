from __future__ import annotations
import json,sys,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
for q in (ROOT/'research'/'nextgen_p0',):
    if str(q) not in sys.path:sys.path.insert(0,str(q))
from benchmark import load_raw_intervals,canonicalize
DATA=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz'
P5=ROOT/'research'/'nextgen_p5'/'dense_boundary_oof_curves_v1.json'
LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json')
OUT=ROOT/'research'/'nextgen_p11'/'memory_disagreement_query_diagnosis_v1.json'
def norm(X):return X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-8)
def top5(A,ya,B):
 S=B@A.T;p=S[:,ya==1];n=S[:,ya==0];kp=min(5,p.shape[1]);kn=min(5,n.shape[1]);return np.partition(p,p.shape[1]-kp,axis=1)[:,-kp:].mean(1)-np.partition(n,n.shape[1]-kn,axis=1)[:,-kn:].mean(1)
def keepfrac(src,a,b,rec):
 sp=rec[src]['coarse_keep'];kept=sum(max(0.,min(float(b),float(z))-max(float(a),float(x))) for x,z in sp);return min(1.,max(0.,kept/max(1e-9,float(b)-float(a))))
def choose_thr(y,s):
 vals=np.unique(s);cand=np.r_[vals[0]-1e-6,(vals[:-1]+vals[1:])/2,vals[-1]+1e-6];best=None
 for t in cand:
  p=s>=t;kr=np.mean(p[y==1]);acc=np.mean(p==y);dr=np.mean(~p[y==0]);key=(kr>=.9,acc,dr,-abs(t))
  if best is None or key>best[0]:best=(key,float(t))
 return best[1]
def main():
 z=np.load(DATA,allow_pickle=True);X=z['X'].astype(np.float32);y=z['y'].astype(int);g=z['group'].astype(str);f=z['fold'].astype(int);src=z['source'].astype(str);st=z['start'].astype(float);en=z['end'].astype(float);ids=z['label_id'].astype(str);dur=z['duration'].astype(float)
 d=json.loads(P5.read_text(encoding='utf-8'));rec={r['source']:r for r in d['source_records']};pf=np.array([keepfrac(s,a,b,rec) for s,a,b in zip(src,st,en)])
 _,raw=load_raw_intervals(LABELS);truth=[iv for iv in canonicalize(raw) if iv.primary_eligible];valid={(iv.source,round(float(iv.start),6),round(float(iv.end),6),1 if iv.label=='KEEP' else 0) for iv in truth};eligible=np.array([(s,round(a,6),round(b,6),int(yy)) in valid for s,a,b,yy in zip(src,st,en,y)])
 mem=np.full(len(y),np.nan);thr_by_fold={}
 for hold in sorted(set(f.tolist())):
  tr=f!=hold;te=f==hold;mu=X[tr].mean(0,keepdims=True);Atr=norm(X[tr]-mu);Ate=norm(X[te]-mu);ytr=y[tr];gtr=g[tr];inner=np.full(tr.sum(),np.nan)
  for gg in sorted(set(gtr.tolist())):
   va=gtr==gg;rr=~va;inner[va]=top5(Atr[rr],ytr[rr],Atr[va])
  t=choose_thr(ytr,inner);thr_by_fold[int(hold)]=t;mem[te]=top5(Atr,ytr,Ate)
 rows=[]
 for i in range(len(y)):
  if not eligible[i]:continue
  rows.append({'i':i,'group':g[i],'fold':int(f[i]),'id':ids[i],'source':src[i],'start':float(st[i]),'end':float(en[i]),'duration':float(dur[i]),'y':int(y[i]),'p5_keep_fraction':float(pf[i]),'memory_score':float(mem[i]),'memory_margin':float(mem[i]-thr_by_fold[int(f[i])]),'conflict':float((mem[i]-thr_by_fold[int(f[i])]) + 0.15*max(0.,.5-pf[i]))})
 by={};
 for gg in sorted({r['group'] for r in rows}):
  rr=[r for r in rows if r['group']==gg and r['p5_keep_fraction']<.5];rr=sorted(rr,key=lambda r:(r['conflict'],r['duration']),reverse=True);sel=[]
  for r in rr:
   if not sel or r['source']!=sel[0]['source']:
    sel.append(r)
   if len(sel)==2:break
  if len(sel)<2:
   for r in rr:
    if r not in sel:sel.append(r)
    if len(sel)==2:break
  base=d['source_records']
  by[gg]={'query_candidates':sel,'both_keep':len(sel)==2 and all(r['y']==1 for r in sel),'any_keep':any(r['y']==1 for r in sel),'max_conflict':sel[0]['conflict'] if sel else None,'second_conflict':sel[1]['conflict'] if len(sel)>1 else None}
 out={'schema':'asmr_nextgen_p11_memory_disagreement_query_diagnosis_v1','authority':'RETROSPECTIVE_QUERY_DIAGNOSTIC_ONLY','protocol':'centered top5 M2D memory excludes heldout fold; candidate must be frozen-P5 DELETE (<0.5 keep fraction); rank by memory margin plus weak P5-delete bonus; prefer source diversity; labels used only after query selection','thresholds':thr_by_fold,'groups':by}
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
 for gg,v in by.items():
  print('\n',gg,'max',None if v['max_conflict'] is None else round(v['max_conflict'],4),'anyK',v['any_keep'],'bothK',v['both_keep'])
  for q in v['query_candidates']:print(' ',q['id'],'y',q['y'],'pf',round(q['p5_keep_fraction'],3),'memmargin',round(q['memory_margin'],4),'conf',round(q['conflict'],4),'dur',round(q['duration'],1))
if __name__=='__main__':main()
