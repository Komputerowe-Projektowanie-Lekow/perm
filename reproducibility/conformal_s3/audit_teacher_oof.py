"""Nested (by fold) audit on the out-of-fold predictions of the reference route: marginal vs class-conditional (Mondrian) conformal sets (coverage per class, singletons) and
isotonic calibration bands (20 bins, position of the score relative to its own band). Calibration (Platt, bands, cut points) from 4 folds, evaluation on the 5th, pooled.
Usage: PERM_RESEARCH_ROOT=<research tree> python audit_teacher_oof.py   (one thread, about a minute)"""
import os, pickle, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
R=os.environ['PERM_RESEARCH_ROOT'].rstrip('/')+'/'; T=R+'surrogate_early/ecdhfr_membrane_surrogate_20261122/tables/dataset_v14_qc/'
P=pickle.load(open(R+'flagship_eval/pf_hybrid_cv_20261130/cv_pred.pkl','rb')); ms=pd.read_csv(T+'molecules.csv').set_index('mol_id')
logit=lambda p: np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4))); sig=lambda z: 1/(1+np.exp(-z)); rng=np.random.default_rng(0); GRID=np.linspace(0,1,101)
def load(task):
    k=(f'S3 {task}','desc+fp+Z_flag','RF'); ids,y=P[k][0],P[k][2].astype(int); p=np.mean([P[(f'S3 {task}','desc+fp+Z_flag',l)][1] for l in ('LR','HGB','RF')],0)
    return pd.DataFrame({'p':p,'y':y,'fold':ms.loc[ids,'fold_s3'].to_numpy(),'cl':ms.loc[ids,'scaffold'].fillna('NA').astype(str).to_numpy()})
def band(p,y,cl,B=200):
    codes=pd.factorize(cl)[0]; nc=codes.max()+1; mid=IsotonicRegression(y_min=0,y_max=1,out_of_bounds='clip').fit(p,y).predict(GRID); S=np.empty((B,len(GRID)))
    for b in range(B):
        w=np.bincount(rng.integers(0,nc,nc),minlength=nc)[codes].astype(float); m=w>0; S[b]=IsotonicRegression(y_min=0,y_max=1,out_of_bounds='clip').fit(p[m],y[m],sample_weight=w[m]).predict(GRID)
    lo,hi=np.percentile(S,[5,95],axis=0); return mid,lo,hi
def thr(s,alpha=.1): n=len(s); k=int(np.ceil((n+1)*(1-alpha))); return np.sort(s)[min(k,n)-1] if k<=n else np.inf
for task in ('q','ret_tolc','ret_wt'):
    d=load(task); pl=task!='q'; res=[]; 
    for f in sorted(d.fold.unique()):
        tr,te=d[d.fold!=f].copy(),d[d.fold==f].copy()
        if pl:
            m=LogisticRegression(C=1e6).fit(logit(tr.p.to_numpy())[:,None],tr.y); c,b=float(m.coef_[0,0]),float(m.intercept_[0]); tr['p']=sig(c*logit(tr.p.to_numpy())+b); te['p']=sig(c*logit(te.p.to_numpy())+b)
        mid,lo,hi=band(tr.p.to_numpy(),tr.y.to_numpy(),tr.cl.to_numpy())
        te['lo'],te['hi'],te['mid']=np.interp(te.p,GRID,lo),np.interp(te.p,GRID,hi),np.interp(te.p,GRID,mid)
        # marginal: s = 1-p_y
        t=thr(np.where(tr.y==1,1-tr.p,tr.p)); te['m0']=te.p<=t; te['m1']=(1-te.p)<=t
        # Mondrian: separate threshold per class
        t1=thr((1-tr.p[tr.y==1]).to_numpy()); t0=thr(tr.p[tr.y==0].to_numpy()); te['c0']=te.p<=t0; te['c1']=(1-te.p)<=t1; res.append(te)
    r=pd.concat(res); y=r.y.to_numpy()
    cov=lambda a,b: (np.where(y==1,b,a))
    print(f'\n== {task}: n={len(r)}, share of class 1 = {y.mean():.3f}')
    for name,a,b in (('marginal  ',r.m0.to_numpy(),r.m1.to_numpy()),('Mondrian  ',r.c0.to_numpy(),r.c1.to_numpy())):
        c=np.where(y==1,b,a); print(f'  {name}: coverage overall {c.mean():.3f} | Y=0 {c[y==0].mean():.3f} | Y=1 {c[y==1].mean():.3f} | singletons {(a^b).mean():.3f} (only "0": {(a&~b).mean():.3f}, only "1": {(b&~a).mean():.3f}) | both {(a&b).mean():.3f} | empty {(~a&~b).mean():.3f}')
    r['bin']=pd.qcut(r.p,20,duplicates='drop'); g=r.groupby('bin',observed=True).agg(rate=('y','mean'),lo=('lo','mean'),hi=('hi','mean')); inb=((g.rate>=g.lo)&(g.rate<=g.hi)); print(f'  20 bins (pooled nested folds): observed rate inside band {int(inb.sum())}/{len(g)}')
    print(f'  band centring: mean |isotonic - p| = {np.abs(r.mid-r.p).mean():.3f}; p inside [lo,hi] for {((r.p>=r.lo)&(r.p<=r.hi)).mean():.3f} of molecules; p outside: {(((r.lo>r.p)|(r.hi<r.p))).mean():.3f}')
