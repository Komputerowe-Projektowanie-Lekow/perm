"""Audit of the coverage of the conformal sets (and of calibration bands) on the predictions of a PILOT STUDENT distilled with the release recipe, with fold 0 removed from the teacher
and from the student's pool, on the S3 test molecules of fold 0. Cut points / bands / Platt only from the out-of-fold predictions of the reference route on folds 1-4.
Input: CSV with the pilot's outputs (mol_id, q, ret_tolc, ret_wt); the pilot is an internal research checkpoint and its predictions are not published.
Usage: PERM_RESEARCH_ROOT=<research tree> python audit_pilot_student.py <pilot_predictions.csv>   (one thread, 1-2 minutes)"""
import os, pickle, sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
R = os.environ['PERM_RESEARCH_ROOT'].rstrip('/') + '/'; T = R + 'surrogate_early/ecdhfr_membrane_surrogate_20261122/tables/dataset_v14_qc/'
from pathlib import Path
HERE = Path(__file__).resolve().parent
P = pickle.load(open(R + 'flagship_eval/pf_hybrid_cv_20261130/cv_pred.pkl', 'rb')); ms = pd.read_csv(T + 'molecules.csv').set_index('mol_id')
stu = pd.read_csv(sys.argv[1]).set_index('mol_id'); assert not stu.isna().any().any(), 'pilot predictions incomplete'
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); sig = lambda z: 1 / (1 + np.exp(-z)); rng = np.random.default_rng(0); GRID = np.linspace(0, 1, 101)
def thr(s, a=.1): n = len(s); k = int(np.ceil((n + 1) * (1 - a))); return np.sort(s)[min(k, n) - 1] if k <= n else np.inf
def band(p, y, cl, B=500):
    codes = pd.factorize(cl)[0]; nc = codes.max() + 1; mid = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip').fit(p, y).predict(GRID); Sb = np.empty((B, len(GRID)))
    for b in range(B):
        w = np.bincount(rng.integers(0, nc, nc), minlength=nc)[codes].astype(float); m = w > 0; Sb[b] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip').fit(p[m], y[m], sample_weight=w[m]).predict(GRID)
    lo, hi = np.percentile(Sb, [5, 95], axis=0); return mid, lo, hi
for task in ('q', 'ret_tolc', 'ret_wt'):
    k = (f'S3 {task}', 'desc+fp+Z_flag', 'RF'); ids, y = P[k][0], P[k][2].astype(int); p = np.mean([P[(f'S3 {task}', 'desc+fp+Z_flag', l)][1] for l in ('LR', 'HGB', 'RF')], 0)
    d = pd.DataFrame({'p': p, 'y': y, 'fold': ms.loc[ids, 'fold_s3'].to_numpy(), 'cl': ms.loc[ids, 'scaffold'].fillna('NA').astype(str).to_numpy()}, index=ids)
    tr, te = d[d.fold != 0].copy(), d[d.fold == 0].copy()
    if task != 'q':
        m = LogisticRegression(C=1e6).fit(logit(tr.p.to_numpy())[:, None], tr.y); c, b = float(m.coef_[0, 0]), float(m.intercept_[0]); tr['p'] = sig(c * logit(tr.p.to_numpy()) + b); te['p'] = sig(c * logit(te.p.to_numpy()) + b)
    te = te[te.index.isin(stu.index)].copy(); te['ps'] = stu.loc[te.index, task].to_numpy(); yy = te.y.to_numpy()
    print(f'\n== {task}: fold 0, n={len(te)}, share Y=1 {yy.mean():.3f}')
    print(f'  Brier: teacher (OOF) {np.mean((te.p - te.y) ** 2):.4f} | student {np.mean((te.ps - te.y) ** 2):.4f}   (pilot reference: q .1994, ret_tolc .1410, ret_wt .1333)')
    e = te.ps - te.p; print(f'  student - teacher (both out of sample): MAE {e.abs().mean():.3f}, p95 {e.abs().quantile(.95):.3f}, bias {e.mean():+.3f}, r {np.corrcoef(te.ps, te.p)[0, 1]:.3f}')
    t = thr(np.where(tr.y == 1, 1 - tr.p, tr.p)); t1 = thr((1 - tr.p[tr.y == 1]).to_numpy()); t0 = thr(tr.p[tr.y == 0].to_numpy())
    for who, pp in (('teacher   ', te.p.to_numpy()), ('student   ', te.ps.to_numpy())):
        for name, a, b2 in (('marginal  ', pp <= t, (1 - pp) <= t), ('Mondrian  ', pp <= t0, (1 - pp) <= t1)):
            cv = np.where(yy == 1, b2, a); print(f'  {who} {name}: coverage {cv.mean():.3f} | Y=0 {cv[yy == 0].mean():.3f} | Y=1 {cv[yy == 1].mean():.3f} | singletons {(a ^ b2).mean():.3f} | both {(a & b2).mean():.3f}')
    mid, lo, hi = band(tr.p.to_numpy(), tr.y.to_numpy(), tr.cl.to_numpy())
    for who, pp in (('teacher   ', te.p.to_numpy()), ('student   ', te.ps.to_numpy())):
        for dl in (0.0, 0.05, 0.10):
            L = np.array([lo[np.abs(GRID - x) <= dl + 0.005].min() for x in pp]); H = np.array([hi[np.abs(GRID - x) <= dl + 0.005].max() for x in pp])
            r = pd.DataFrame({'p': pp, 'y': yy, 'L': L, 'H': H}); r['bin'] = pd.qcut(r.p, 8, duplicates='drop'); g = r.groupby('bin', observed=True).agg(rate=('y', 'mean'), L=('L', 'mean'), H=('H', 'mean')); ok = int(((g.rate >= g.L) & (g.rate <= g.H)).sum())
            print(f'  band {who} dilation {dl:.2f}: bins inside band {ok}/{len(g)}, mean width {np.mean(H - L):.3f}')

    # --- variant: Mondrian cut points calibrated on OOF with added student noise (student - teacher residuals of fold 0, WITHOUT labels; fold-0 labels are used only for the test)
    o = np.argsort(te.p.to_numpy()); tp, E = te.p.to_numpy()[o], (te.ps - te.p).to_numpy()[o]; K = 20; ptr = tr.p.to_numpy(); ytr = tr.y.to_numpy()
    pos = np.searchsorted(tp, np.repeat(ptr, K)); lo_i = np.clip(pos - 25, 0, len(tp) - 1); hi_i = np.clip(pos + 25, 1, len(tp)); pick = np.array([rng.integers(a, max(b, a + 1)) for a, b in zip(lo_i, hi_i)]).clip(0, len(tp) - 1)
    pa = np.clip(np.repeat(ptr, K) + E[pick], 0, 1); ya = np.repeat(ytr, K); t1a = thr((1 - pa[ya == 1])); t0a = thr(pa[ya == 0])
    print(f'  Mondrian cut points: from teacher t0={t0:.3f} t1={t1:.3f}  | with student noise t0={t0a:.3f} t1={t1a:.3f}  (t0+t1 >= 1 => no empty sets: {t0 + t1 >= 1} / {t0a + t1a >= 1})')
    pp = te.ps.to_numpy(); a, b2 = pp <= t0a, (1 - pp) <= t1a; cv = np.where(yy == 1, b2, a)
    print(f'  student, Mondrian with noise: coverage {cv.mean():.3f} | Y=0 {cv[yy == 0].mean():.3f} | Y=1 {cv[yy == 1].mean():.3f} | singletons {(a ^ b2).mean():.3f} | both {(a & b2).mean():.3f} | empty {(~a & ~b2).mean():.3f}')
