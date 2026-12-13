from __future__ import annotations
import json,pathlib,math
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

ROOT=pathlib.Path(__file__).resolve().parents[2]
TRAIN=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\openflam_exact12_center10_v1.npz')
TMETA=TRAIN.with_suffix('.json')
CAND=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\openflam_p5_candidate_band_stride10_v1.npz')
CMETA=CAND.with_suffix('.json')
P5=ROOT/'research'/'nextgen_p5'/'dense_boundary_oof_curves_v1.json'
LOAO=ROOT/'research'/'nextgen_p14'/'openflam_p5_localbasic_leaveonealbum_v1.json'
OUT=ROOT/'research'/'nextgen_p14'/'openflam_candidate_band_loao_geometry_v1.json'

def rates(y,p):
 y=np.asarray(y,int);p=np.asarray(p,bool)
 return {'accuracy':float(np.mean(y==p)),'keep_recall':float(np.mean(p[y==1])),'delete_recall':float(np.mean(~p[y==0])),'tp':int(np.sum(p&(y==1))),'tn':int(np.sum((~p)&(y==0))),'fp':int(np.sum(p&(y==0))),'fn':int(np.sum((~p)&(y==1)))}
def overlap(spans,a,b):return sum(max(0.,min(b,float(z))-max(a,float(x))) for x,z in spans)
def subtract(spans,cuts):
 out=[]
 for a,b in spans:
  parts=[[float(a),float(b)]]
  for x,z in cuts:
   nxt=[]
   for u,v in parts:
    if z<=u or x>=v:nxt.append([u,v]);continue
    if x>u:nxt.append([u,min(x,v)])
    if z<v:nxt.append([max(z,u),v])
   parts=nxt
   if not parts:break
  out += [(u,v) for u,v in parts if v-u>1e-6]
 return out
def merge(spans):
 if not spans:return []
 s=sorted((float(a),float(b)) for a,b in spans);o=[[s[0][0],s[0][1]]]
 for a,b in s[1:]:
  if a<=o[-1][1]+1e-6:o[-1][1]=max(o[-1][1],b)
  else:o.append([a,b])
 return [(a,b) for a,b in o]
def logit_frac(f):
 p=np.clip(.02+.96*np.asarray(f,float),1e-5,1-1e-5);return np.log(p/(1-p))
def main():
 z=np.load(TRAIN,allow_pickle=True);S=z['local'].astype(np.float32);y=z['y'].astype(int);g=z['groups'].astype(str);tm=json.load(open(TMETA,encoding='utf-8'))['rows_meta']
 X=np.concatenate([S.mean(1),S.std(1),np.abs(np.diff(S,axis=1)).mean(1)],1).astype(np.float32)
 p5=json.load(open(P5,encoding='utf-8'));rec={r['source']:r for r in p5['source_records']}
 tf=np.array([overlap(rec[r['source']]['coarse_keep'],float(r['start_s']),float(r['end_s']))/(float(r['end_s'])-float(r['start_s'])) for r in tm]);tl=logit_frac(tf)
 loao=json.load(open(LOAO,encoding='utf-8'));sel={r['held_group']:r for r in loao['folds']}
 cz=np.load(CAND,allow_pickle=True);CX=cz['features'].astype(np.float32);cent=cz['centers'].astype(float);cg=cz['groups'].astype(str);cs=cz['sources'].astype(str);cm=json.load(open(CMETA,encoding='utf-8'))['rows_meta'];assert len(CX)==len(cm)
 cfrac=np.array([overlap(rec[s]['coarse_keep'],max(0,c-6),c+6)/12. for s,c in zip(cs,cent)]);cl=logit_frac(cfrac);cp=np.full(len(CX),np.nan);ck=np.zeros(len(CX),bool);group_diag={}
 for gg in sorted(set(cg.tolist())):
  tr=g!=gg;ix=np.where(cg==gg)[0];s=sel[gg];pc=int(s['pca']);C=float(s['C']);th=float(s['threshold'])
  sc=StandardScaler().fit(X[tr]);A=sc.transform(X[tr]);B=sc.transform(CX[ix]);pca=PCA(n_components=pc,whiten=True,svd_solver='randomized',random_state=0).fit(A);A=pca.transform(A);B=pca.transform(B);A=np.c_[tl[tr],A];B=np.c_[cl[ix],B];m=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(A,y[tr]);pr=m.predict_proba(B)[:,1];cp[ix]=pr;ck[ix]=pr>=th;group_diag[gg]={'n_windows':len(ix),'pca':pc,'C':C,'threshold':th,'delete_windows':int(np.sum(~ck[ix]))}
 # conservative geometry: only subtract portions of existing P5 keep covered by a candidate DELETE 10s window.
 cuts_by={}
 for s,c,k in zip(cs,cent,ck):
  if not k:cuts_by.setdefault(s,[]).append((max(0,c-5),c+5))
 corrected={}
 for s,r in rec.items():corrected[s]=subtract(r['coarse_keep'],merge(cuts_by.get(s,[])))
 base_frac=[];corr_frac=[]
 for r in tm:
  a=float(r['start_s']);b=float(r['end_s']);base_frac.append(overlap(rec[r['source']]['coarse_keep'],a,b)/(b-a));corr_frac.append(overlap(corrected[r['source']],a,b)/(b-a))
 base=np.asarray(base_frac)>=.5;pred=np.asarray(corr_frac)>=.5
 bm=rates(y,base);cmx=rates(y,pred)
 total_base=sum(sum(float(b)-float(a) for a,b in r['coarse_keep']) for r in rec.values());total_corr=sum(sum(float(b)-float(a) for a,b in corrected[s]) for s in corrected);seg_base=sum(len(r['coarse_keep']) for r in rec.values());seg_corr=sum(len(corrected[s]) for s in corrected)
 changes=[]
 for i,r in enumerate(tm):
  if bool(base[i])!=bool(pred[i]):changes.append({'id':r['id'],'group':r['group'],'kind':r['kind'],'source':r['source'],'base_fraction':base_frac[i],'corrected_fraction':corr_frac[i],'base_pred':'KEEP' if base[i] else 'DELETE','corrected_pred':'KEEP' if pred[i] else 'DELETE','fix':bool(base[i]!=(y[i]==1) and pred[i]==(y[i]==1)),'harm':bool(base[i]==(y[i]==1) and pred[i]!=(y[i]==1))})
 # independent A/B geometry report; labels are reported only after all scoring is frozen.
 ab=[];source=r'D:\ASMR\RJ343489\03 左耳.wav'
 for name,a,b in [('A',1434.967741935484,1446.967741935484),('B',1524.,1536.)]:
  bf=overlap(rec[source]['coarse_keep'],a,b)/(b-a);cf=overlap(corrected[source],a,b)/(b-a);ab.append({'clip':name,'known_human_truth':'DELETE','base_fraction':bf,'corrected_fraction':cf,'base_pred':'KEEP' if bf>=.5 else 'DELETE','corrected_pred':'KEEP' if cf>=.5 else 'DELETE'})
 out={'schema':'asmr_nextgen_p14_openflam_candidate_band_loao_geometry_v1','authority':'STRICT_GROUP_HELDOUT_OPENFLAM_HEADS; CONSERVATIVE_GEOMETRY_SCREEN; CURRENT_AB_LABELS_NOT_USED_FOR_FIT_OR_SCORING','policy':'Score stride10 windows only in frozen P5 KEEP±10s band using per-group LOAO heads. Candidate DELETE subtracts its 10s window from existing P5 keep; never opens P5 delete regions. This is a research geometry screen, not production policy or final DP integration.','p5_direct':bm,'candidate':cmx,'delta':{'accuracy':cmx['accuracy']-bm['accuracy'],'keep_recall':cmx['keep_recall']-bm['keep_recall'],'delete_recall':cmx['delete_recall']-bm['delete_recall']},'geometry':{'p5_keep_hours':total_base/3600,'corrected_keep_hours':total_corr/3600,'removed_hours':(total_base-total_corr)/3600,'removed_fraction':(total_base-total_corr)/total_base,'p5_segments':seg_base,'corrected_segments':seg_corr},'window_summary':{'n':len(CX),'delete_windows':int(np.sum(~ck)),'keep_windows':int(np.sum(ck))},'changes':{'n':len(changes),'fixes':sum(x['fix'] for x in changes),'harms':sum(x['harm'] for x in changes),'rows':changes},'independent_AB':ab,'groups':group_diag}
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in out.items() if k not in ('groups',)},ensure_ascii=False,indent=2)[:24000])
if __name__=='__main__':main()
