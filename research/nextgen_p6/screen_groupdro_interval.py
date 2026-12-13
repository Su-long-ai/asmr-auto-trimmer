from __future__ import annotations
import json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

DATA=Path(r'research/nextgen_p1/generated/m2d_interval_dataset_v1.npz')
OUT=Path(r'research/nextgen_p6/groupdro_m2d_interval_oof_v1.json')
ETAS=(0.0,.01,.03,.1,.3,1.0); SEED=20261213

def met(y,p,w):
 keep=y==1;dele=~keep
 return {'accuracy':float(np.sum(w*(p==y))/np.sum(w)),'keep_recall':float(np.sum(w[keep]*p[keep])/np.sum(w[keep])) if np.any(keep) else None,'delete_recall':float(np.sum(w[dele]*(~p[dele]))/np.sum(w[dele])) if np.any(dele) else None}

def choose_t(y,score,w):
 ps=1/(1+np.exp(-np.clip(score,-30,30))); vals=np.unique(np.r_[0.,ps,1.]);best=None
 for t in vals:
  m=met(y,ps>=t,w);feas=m['keep_recall']>=.90;key=(1 if feas else 0,m['accuracy'],m['delete_recall'],-abs(float(t)-.5))
  if best is None or key>best[0]:best=(key,float(t),m)
 return best[1],best[2]

def macro(groups,y,p,w):
 rows=[]
 for g in sorted(set(groups.tolist())):
  m=groups==g;rows.append((g,met(y[m],p[m],w[m])))
 ks=[x['keep_recall'] for _,x in rows if x['keep_recall'] is not None];ds=[x['delete_recall'] for _,x in rows if x['delete_recall'] is not None];acs=[x['accuracy'] for _,x in rows];q=max(1,math.ceil(len(ks)*.25))
 return {'album_equal_accuracy':float(np.mean(acs)),'album_equal_keep_recall':float(np.mean(ks)),'album_equal_delete_recall':float(np.mean(ds)),'worst_keep_quartile':float(np.mean(np.sort(ks)[:q])),'keep_groups_below_0_80':int(np.sum(np.array(ks)<.8))}

def train_dro(Z,y,w,groups,eta,seed):
 torch.manual_seed(seed); device='cuda' if torch.cuda.is_available() else 'cpu'
 X=torch.tensor(Z,dtype=torch.float32,device=device); Y=torch.tensor(y,dtype=torch.float32,device=device); W=torch.tensor(w,dtype=torch.float32,device=device)
 ug=sorted(set(groups.tolist())); mp={g:i for i,g in enumerate(ug)}; gi=torch.tensor([mp[g] for g in groups],dtype=torch.long,device=device); ng=len(ug)
 den=torch.zeros(ng,device=device).scatter_add_(0,gi,W).clamp_min(1e-8)
 model=nn.Linear(Z.shape[1],1).to(device); nn.init.zeros_(model.weight); nn.init.zeros_(model.bias)
 opt=torch.optim.AdamW(model.parameters(),lr=.035,weight_decay=2e-3); q=torch.ones(ng,device=device)/ng; best=1e30; state=None
 for epoch in range(180):
  logits=model(X).squeeze(1); L=nn.functional.binary_cross_entropy_with_logits(logits,Y,reduction='none')
  num=torch.zeros(ng,device=device).scatter_add_(0,gi,L*W); G=num/den
  if eta>0:
   with torch.no_grad(): q*=torch.exp(float(eta)*G.detach().clamp(max=10)); q/=q.sum()
  loss=(q*G).sum(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
  if epoch%5==0 or epoch==179:
   v=float(torch.max(G).detach())
   if v<best: best=v; state={k:v0.detach().cpu().clone() for k,v0 in model.state_dict().items()}
 model.load_state_dict(state); return model.cpu(),q.detach().cpu().numpy().tolist()
def main():
 z=np.load(DATA,allow_pickle=True);X=z['X'].astype(np.float32);y=z['y'].astype(int);w=z['duration'].astype(float);folds=z['fold'].astype(int);groups=z['group'].astype(str);t0=time.time();cache={}
 for hold in sorted(set(folds.tolist())):
  tr=folds!=hold;te=folds==hold;ncomp=min(64,int(tr.sum())-1,X.shape[1]);pca=PCA(n_components=ncomp,svd_solver='randomized',random_state=0);A=pca.fit_transform(X[tr]);B=pca.transform(X[te]);mu=A.mean(0);sd=A.std(0)+1e-6;cache[hold]=(tr,te,(A-mu)/sd,(B-mu)/sd);print('PCA',hold,'done',flush=True)
 reports={}
 for eta in ETAS:
  oof=np.full(len(y),np.nan);pred=np.zeros(len(y),bool);fr=[]
  for hold,(tr,te,A,B) in cache.items():
   model,q=train_dro(A,y[tr],w[tr],groups[tr],eta,SEED+hold)
   with torch.inference_mode():str_tr=model(torch.tensor(A,dtype=torch.float32)).squeeze(1).numpy();str_te=model(torch.tensor(B,dtype=torch.float32)).squeeze(1).numpy()
   th,tm=choose_t(y[tr],str_tr,w[tr]);pp=1/(1+np.exp(-np.clip(str_te,-30,30)));oof[te]=pp;pred[te]=pp>=th;fr.append({'fold':int(hold),'threshold':th,'train_metrics':tm,'test_metrics':met(y[te],pred[te],w[te]),'test_groups':sorted(set(groups[te].tolist())),'q_max':float(max(q)),'q_min':float(min(q))})
  mm=met(y,pred,w);mm['auc']=float(roc_auc_score(y,oof,sample_weight=w));mm.update(macro(groups,y,pred,w));reports[str(eta)]={'metrics':mm,'folds':fr};print('ETA',eta,json.dumps(mm,ensure_ascii=False),flush=True)
 OUT.write_text(json.dumps({'schema':'asmr_nextgen_p6_groupdro_m2d_interval_oof_v1','authority':'RESEARCH_SCREEN_NO_PRODUCTION_CHANGE','protocol':'existing album-group outer folds; one train-only PCA64 per fold reused across eta; linear head; duration-weighted group losses; GroupDRO exponential weights; threshold chosen on training set','etas':reports,'elapsed_s':time.time()-t0},ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()

