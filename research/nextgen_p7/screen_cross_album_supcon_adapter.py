from __future__ import annotations
import json,math,sys,time,random
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[2];LEGACY=Path(r'D:\cpod\speech_vad_eval');sys.path.insert(0,str(LEGACY))
for q in (ROOT/'research'/'nextgen_p0',ROOT/'research'/'nextgen_p2'):
 if str(q) not in sys.path:sys.path.insert(0,str(q))
import asmr_v2_shadow as core
from benchmark import load_raw_intervals,canonicalize
from segment_dp import select_segments
from eval_dualhead_dp_oof import logit,mov,ov
LAB=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz';UNLAB=Path(r'D:\ASMR\_P7_CACHE\unlabeled_m2d_windows32_v1.npz');LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack';LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json');OUT=ROOT/'research'/'nextgen_p7'/'cross_album_supcon_adapter_fixed_dp_v1.json'
WEIGHTS=(0.,.1,.3,1.);PCA_N=128;LAT=64;EPOCHS=180;TEMP=.15;A=.15;B=.25;BIAS=.25;COST=4.;MIN=6.;DEV='cuda' if torch.cuda.is_available() else 'cpu'
class Net(nn.Module):
 def __init__(self):super().__init__();self.enc=nn.Sequential(nn.Linear(PCA_N,LAT),nn.GELU(),nn.LayerNorm(LAT));self.head=nn.Linear(LAT,1)
 def forward(self,x):z=self.enc(x);return self.head(z).squeeze(-1),z
def seed(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s) if torch.cuda.is_available() else None
def supcon(z,y,g):
 z=nn.functional.normalize(z,dim=1);sim=z@z.T/TEMP;n=len(y);eye=torch.eye(n,dtype=torch.bool,device=z.device);samey=y[:,None]==y[None,:];diffg=g[:,None]!=g[None,:];pos=samey&diffg&(~eye);neg=(~samey)&(~eye);valid=pos|neg;mx=torch.where(valid,sim,torch.tensor(-1e9,device=z.device));den=torch.logsumexp(mx,dim=1);num=torch.logsumexp(torch.where(pos,sim,torch.tensor(-1e9,device=z.device)),dim=1);ok=pos.any(1);return (den[ok]-num[ok]).mean()
def train(X,y,w,g,cw,sd):
 seed(sd);ug=sorted(set(g.tolist()));gm={a:i for i,a in enumerate(ug)};gi=np.array([gm[a] for a in g],np.int64);m=Net().to(DEV);opt=torch.optim.AdamW(m.parameters(),lr=2e-3,weight_decay=2e-3);xx=torch.from_numpy(X.astype(np.float32)).to(DEV);yy=torch.from_numpy(y.astype(np.float32)).to(DEV);ww=torch.from_numpy((w/w.mean()).astype(np.float32)).to(DEV);gg=torch.from_numpy(gi).to(DEV);bce=nn.BCEWithLogitsLoss(reduction='none');best=None;bl=1e99
 for ep in range(EPOCHS):
  m.train();opt.zero_grad(set_to_none=True);lo,z=m(xx);ld=(bce(lo,yy)*ww).mean();lc=supcon(z,yy.long(),gg);loss=ld+float(cw)*lc;loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
  if float(ld.detach())<bl:bl=float(ld.detach());best={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
 m.load_state_dict(best);m.eval();
 with torch.inference_mode():_,zz=m(xx)
 cal=LogisticRegression(C=1,max_iter=4000,solver='liblinear',random_state=sd).fit(zz.cpu().numpy(),y,sample_weight=w);return m,cal,bl
def lat(m,X):
 out=[]
 for i in range(0,len(X),4096):
  t=torch.from_numpy(X[i:i+4096].astype(np.float32)).to(DEV)
  with torch.inference_mode():_,z=m(t)
  out.append(z.cpu().numpy())
 return np.concatenate(out)
def zero():return {'kt':0.,'dt':0.,'kc':0.,'dc':0.}
def met(q):
 d=q['kt']+q['dt'];return {'accuracy':(q['kc']+q['dc'])/d if d else None,'keep_recall':q['kc']/q['kt'] if q['kt'] else None,'delete_recall':q['dc']/q['dt'] if q['dt'] else None,**q}
def macro(p):
 vals=[v for v in p.values() if v['accuracy'] is not None];ks=[(g,v['keep_recall']) for g,v in p.items() if v['keep_recall'] is not None];ds=[v['delete_recall'] for v in p.values() if v['delete_recall'] is not None];qn=max(1,math.ceil(len(ks)*.25));wk=sorted(ks,key=lambda x:x[1])[:qn];return {'album_equal_accuracy':float(np.mean([v['accuracy'] for v in vals])),'album_equal_keep_recall':float(np.mean([v for _,v in ks])),'album_equal_delete_recall':float(np.mean(ds)),'worst_keep_quartile':float(np.mean([v for _,v in wk])),'worst_keep_groups':wk,'keep_groups_below_0_80':int(sum(v<.8 for _,v in ks))}
def summ(p):
 q=zero()
 for v in p.values():
  for k in q:q[k]+=v[k]
 x=met(q);x.update(macro(p));return x
def main():
 z=np.load(LAB,allow_pickle=True);X=z['X'].astype(np.float32);y=z['y'].astype(int);w=z['duration'].astype(float);g=z['group'].astype(str);fold=z['fold'].astype(int);u=np.load(UNLAB,allow_pickle=True);UX=u['X'].astype(np.float32);UG=u['group'].astype(str);fmap={gg:int(np.unique(fold[g==gg])[0]) for gg in sorted(set(g.tolist()))};UF=np.array([fmap[x] for x in UG],int);_,raw=load_raw_intervals(LABELS);truth=[x for x in canonicalize(raw) if x.primary_eligible];bys=defaultdict(list)
 for iv in truth:bys[iv.source].append(iv)
 li=json.loads((LOCAL/'index.json').read_text(encoding='utf-8'));inter={str(c):{'y':[],'p':[],'w':[]} for c in WEIGHTS};full={str(c):{} for c in WEIGHTS};logs=[];t0=time.time()
 for of in sorted(set(fold.tolist())):
  tr=fold!=of;te=fold==of;utr=UF!=of;sc=StandardScaler().fit(UX[utr]);U=sc.transform(UX[utr]).astype(np.float32);pca=PCA(PCA_N,svd_solver='randomized',random_state=of).fit(U);Xtr=pca.transform(sc.transform(X[tr])).astype(np.float32);Xte=pca.transform(sc.transform(X[te])).astype(np.float32);models={}
  for cw in WEIGHTS:
   m,cal,ll=train(Xtr,y[tr],w[tr],g[tr],cw,2000+of*10+int(cw*10));pp=cal.predict_proba(lat(m,Xte))[:,1];key=str(cw);inter[key]['y']+=y[te].tolist();inter[key]['p']+=pp.tolist();inter[key]['w']+=w[te].tolist();models[key]=(m,cal,ll)
  hgroups={gg for gg,ff in fmap.items() if ff==of};gq={str(c):defaultdict(zero) for c in WEIGHTS}
  for rr in [r for r in li['rows'] if r['group'] in hgroups]:
   F,c,dur,info=core.extract_decision_features(Path(rr['source']));F=np.asarray(F,np.float32);c=np.asarray(c,float);T=pca.transform(sc.transform(F)).astype(np.float32);zl=np.load(LOCAL/rr['file']);p1=zl['p_keep'].astype(float);cc=zl['centers'].astype(float)
   if len(c)!=len(cc) or not np.allclose(c,cc,atol=1e-6):raise RuntimeError(rr['source'])
   stride=float(np.median(np.diff(c))) if len(c)>1 else 1;base=max(0,float(c[0]-stride/2));l1=logit(p1);con=l1-mov(l1,max(1,round(60/stride)))
   for cw in WEIGHTS:
    key=str(cw);m,cal,_=models[key];p2=cal.predict_proba(lat(m,T))[:,1];uv=A*l1+(1-A)*logit(p2)+B*con+BIAS;seg=select_segments(uv,frame_s=stride,segment_cost=COST,min_keep_s=MIN);sp=[[max(0,base+a),min(float(dur),base+b)] for a,b in seg if b>a];q=gq[key][rr['group']]
    for iv in bys[rr['source']]:
     kept=ov(iv.start,iv.end,sp)
     if iv.label=='KEEP':q['kt']+=iv.duration;q['kc']+=kept
     else:q['dt']+=iv.duration;q['dc']+=iv.duration-kept
  for key in gq:
   for gg,q in gq[key].items():full[key][gg]=met(q)
  logs.append({'fold':int(of),'held_groups':sorted(hgroups),'models':{k:{'label_loss':v[2]} for k,v in models.items()}});print('FOLD',of,'held',sorted(hgroups),'elapsed',round(time.time()-t0,1),flush=True)
 out={'schema':'asmr_nextgen_p7_cross_album_supcon_adapter_fixed_dp_v1','authority':'RESEARCH_STRICT_ALBUM_FOLD_HELDOUT_NO_PRODUCTION_CHANGE','protocol':{'weights':WEIGHTS,'pca':PCA_N,'latent':LAT,'temperature':TEMP,'epochs':EPOCHS,'contrastive':'same KEEP/DELETE across different training albums are positives; opposite labels negatives; same-label same-album ignored','deployment':'replace P5 interval head only; local/context/DP frozen'},'results':{},'folds':logs}
 for cw in WEIGHTS:
  key=str(cw);a=inter[key];yy=np.array(a['y']);pp=np.array(a['p']);ww=np.array(a['w']);pr=pp>=.5;im={'duration_weighted_accuracy':float(np.average(pr==yy,weights=ww)),'keep_recall':float(np.average(pr[yy==1],weights=ww[yy==1])),'delete_recall':float(np.average((~pr)[yy==0],weights=ww[yy==0]))};fm=summ(full[key]);out['results'][key]={'interval':im,'fixed_dp':fm,'per_group':full[key]};print('WEIGHT',cw,'INTERVAL',json.dumps(im,ensure_ascii=False),'DP',json.dumps(fm,ensure_ascii=False),flush=True)
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('SAVED',OUT,flush=True)
if __name__=='__main__':main()
