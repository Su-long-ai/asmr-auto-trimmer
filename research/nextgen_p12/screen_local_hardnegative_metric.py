from __future__ import annotations
import json,math,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler,normalize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz'
OUT=ROOT/'research'/'nextgen_p12'/'local_hardnegative_metric_interval_oof_v1.json'
DEV='cuda' if torch.cuda.is_available() else 'cpu'; PCA_N=64; EPOCHS=220
CONFIGS={
 'identity':None,
 'r4_m0.10_a1':(4,.10,1.0),
 'r8_m0.10_a1':(8,.10,1.0),
 'r8_m0.20_a1':(8,.20,1.0),
 'r8_m0.10_a3':(8,.10,3.0),
 'r16_m0.10_a1':(16,.10,1.0),
}

def seed(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s) if torch.cuda.is_available() else None
class Resid(nn.Module):
 def __init__(self,rank):
  super().__init__();self.A=nn.Linear(PCA_N,rank,bias=False);self.B=nn.Linear(rank,PCA_N,bias=False);nn.init.kaiming_uniform_(self.A.weight,a=math.sqrt(5));nn.init.zeros_(self.B.weight)
 def forward(self,x):return nn.functional.normalize(x+self.B(self.A(x)),dim=1)
def triplets(X,y,g):
 # X is L2 normalized original PCA geometry. Positive and negative are both cross-album.
 sim=X@X.T;n=len(y);np.fill_diagonal(sim,-9.0);pos=[];neg=[];conf=[]
 for i in range(n):
  pm=(y==y[i])&(g!=g[i]);nm=(y!=y[i])&(g!=g[i])
  if not pm.any() or not nm.any():continue
  jp=np.where(pm)[0][np.argmax(sim[i,pm])];jn=np.where(nm)[0][np.argmax(sim[i,nm])]
  pos.append((i,jp));neg.append(jn);conf.append(float(sim[i,jn]-sim[i,jp]))
 return np.asarray([a for a,b in pos],int),np.asarray([b for a,b in pos],int),np.asarray(neg,int),np.asarray(conf,float)
def train_metric(X,y,g,rank,margin,anchor,sd):
 seed(sd);ia,ip,inn,conf=triplets(X,y,g);m=Resid(rank).to(DEV);opt=torch.optim.AdamW(m.parameters(),lr=2e-3,weight_decay=2e-3);xx=torch.from_numpy(X.astype(np.float32)).to(DEV);ta=torch.from_numpy(ia).to(DEV);tp=torch.from_numpy(ip).to(DEV);tn=torch.from_numpy(inn).to(DEV);cw=torch.from_numpy((1+2/(1+np.exp(-conf/0.08))).astype(np.float32)).to(DEV);best=None;bl=1e9
 for ep in range(EPOCHS):
  m.train();z=m(xx);sp=(z[ta]*z[tp]).sum(1);sn=(z[ta]*z[tn]).sum(1);lt=(torch.relu(float(margin)+sn-sp)*cw).mean();la=(1-(z*xx).sum(1)).mean();loss=lt+float(anchor)*la;opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step()
  if float(loss.detach())<bl:bl=float(loss.detach());best={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
 m.load_state_dict(best);m.eval();return m,{'triplets':len(ia),'conflict_mean':float(conf.mean()),'conflict_p90':float(np.quantile(conf,.9)),'loss':bl}
def apply(m,X):
 if m is None:return normalize(X)
 with torch.inference_mode():return m(torch.from_numpy(X.astype(np.float32)).to(DEV)).cpu().numpy()
def rates(y,p,w):
 y=np.asarray(y,int);p=np.asarray(p,bool);w=np.asarray(w,float);den=w.sum();return {'accuracy':float(np.sum(w*(p==y))/den),'keep_recall':float(np.sum(w[y==1]*p[y==1])/w[y==1].sum()),'delete_recall':float(np.sum(w[y==0]*(~p[y==0]))/w[y==0].sum())}
def macro(g,y,p,w):
 per={}
 for gg in sorted(set(g.tolist())):
  q=g==gg;per[gg]=rates(y[q],p[q],w[q])
 ks=[(gg,v['keep_recall']) for gg,v in per.items() if np.any(y[g==gg]==1)];ds=[v['delete_recall'] for gg,v in per.items() if np.any(y[g==gg]==0)];q=max(1,math.ceil(len(ks)*.25));wk=sorted(ks,key=lambda z:z[1])[:q]
 return {'album_equal_accuracy':float(np.mean([v['accuracy'] for v in per.values()])), 'album_equal_keep_recall':float(np.mean([v for _,v in ks])), 'album_equal_delete_recall':float(np.mean(ds)), 'worst_keep_quartile':float(np.mean([v for _,v in wk])), 'worst_keep_groups':wk,'keep_groups_below_0_80':int(sum(v<.8 for _,v in ks)),'per_group':per}
def main():
 z=np.load(DATA,allow_pickle=True);X=z['X'].astype(np.float32);y=z['y'].astype(int);w=z['duration'].astype(float);g=z['group'].astype(str);fold=z['fold'].astype(int);oof={k:np.full(len(y),np.nan) for k in CONFIGS};logs=[];t0=time.time()
 for of in sorted(set(fold.tolist())):
  tr=fold!=of;te=fold==of;sc=StandardScaler().fit(X[tr]);A=sc.transform(X[tr]);B=sc.transform(X[te]);pc=PCA(PCA_N,whiten=True,svd_solver='randomized',random_state=100+of).fit(A);Atr=normalize(pc.transform(A));Bte=normalize(pc.transform(B));fd={'fold':int(of),'held_groups':sorted(set(g[te].tolist())),'configs':{}}
  for ci,(name,cfg) in enumerate(CONFIGS.items()):
   if cfg is None:m=None;diag={'identity':True}
   else:m,diag=train_metric(Atr,y[tr],g[tr],*cfg,sd=7000+of*20+ci)
   Ztr=apply(m,Atr);Zte=apply(m,Bte);head=LogisticRegression(C=.3,max_iter=4000,solver='liblinear',random_state=of).fit(Ztr,y[tr],sample_weight=w[tr]);oof[name][te]=head.predict_proba(Zte)[:,1];fd['configs'][name]=diag
  logs.append(fd);print('FOLD',of,'held',fd['held_groups'],'elapsed',round(time.time()-t0,1),flush=True)
 out={'schema':'asmr_nextgen_p12_local_hardnegative_metric_interval_oof_v1','authority':'STRICT_EXISTING_ALBUM_FOLD_HELDOUT_INTERVAL_SCREEN_ONLY','protocol':'PCA64 train-fold only; nearest cross-album same-label positive + nearest cross-album opposite-label hard negative; low-rank zero-init residual cosine metric; triplet margin + identity anchor; weighted logistic head; threshold fixed 0.5','configs':{},'folds':logs}
 for name,p in oof.items():
  pred=p>=.5;m=rates(y,pred,w);m.update(macro(g,y,pred,w));out['configs'][name]=m;print(name,json.dumps({k:v for k,v in m.items() if k!='per_group'},ensure_ascii=False),flush=True)
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('SAVED',OUT,flush=True)
if __name__=='__main__':main()

