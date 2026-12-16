"""Class-conditional (Mondrian) split-conformal cut points at the 90 % level for the S3 outputs of perm-1-mono (q, ret_tolc, ret_wt).
Input (research data, not redistributed): out-of-fold predictions of the reference route (5-fold CV; mean of the LR/HGB/RF probabilities per task) and the binary S3 labels.
Platt scaling for ret_tolc and ret_wt exactly as in production (LogisticRegression(C=1e6) on the logit of the mean, fitted on the whole out-of-fold pool).
Nonconformity: s(x,1) = 1 - p, s(x,0) = p. Class threshold = the ceil((n_c + 1)(1 - alpha))-th smallest score among the molecules of class c (finite-sample correction).
Class 0 is in the set if p <= t0, class 1 if 1 - p <= t1; hence negative if p < low = 1 - t1, positive if p > high = t0, uncertain otherwise; t0 + t1 >= 1 means no empty sets.
Usage: PERM_RESEARCH_ROOT=<research tree> python calibrate_sets.py [out.json]   (one thread, seconds)"""
import json, os, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
HERE = Path(__file__).resolve().parent; R = Path(os.environ['PERM_RESEARCH_ROOT']); ALPHA = 0.10; TASKS = ('q', 'ret_tolc', 'ret_wt'); PLATT = ('ret_tolc', 'ret_wt')
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'results/s3_sets90.json'
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); sig = lambda z: 1 / (1 + np.exp(-z))
def threshold(scores, alpha=ALPHA):
    n = len(scores); k = int(np.ceil((n + 1) * (1 - alpha))); assert k <= n, f'too few molecules ({n}) for level {1 - alpha}'; return float(np.sort(scores)[k - 1])
P = pickle.load(open(R / 'flagship_eval/pf_hybrid_cv_20261130/cv_pred.pkl', 'rb')); res = {}
for task in TASKS:
    key = lambda l: (f'S3 {task}', 'desc+fp+Z_flag', l); y = P[key('RF')][2].astype(int); p = np.mean([P[key(l)][1] for l in ('LR', 'HGB', 'RF')], 0); platt = None
    if task in PLATT:
        m = LogisticRegression(C=1e6).fit(logit(p)[:, None], y); platt = [float(m.coef_[0, 0]), float(m.intercept_[0])]; p = sig(platt[0] * logit(p) + platt[1])
    t0 = threshold(p[y == 0]); t1 = threshold(1 - p[y == 1]); assert t0 + t1 >= 1, (task, t0, t1)
    res[task] = dict(n0=int((y == 0).sum()), n1=int((y == 1).sum()), positive_rate=round(float(y.mean()), 4), platt_oof=platt, t0=t0, t1=t1, low=1 - t1, high=t0,
                     uncertain_share_oof=round(float(((p >= 1 - t1) & (p <= t0)).mean()), 4))
    print(f"{task:9s} n0={res[task]['n0']:5d} n1={res[task]['n1']:5d}  t0={t0:.6f} t1={t1:.6f}  ->  negative p < {1 - t1:.4f} | uncertain {1 - t1:.4f} <= p <= {t0:.4f} | positive p > {t0:.4f}   (uncertain share on OOF: {res[task]['uncertain_share_oof']:.3f})")
json.dump(dict(alpha=ALPHA, level=1 - ALPHA, tasks=res), open(OUT, 'w'), indent=1); print('written', OUT.name)
