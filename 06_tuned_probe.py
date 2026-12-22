#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STEP 6 - Linear probe of the encoders: clean comparison with the clinical baseline
=================================================================================
Context. Diagnostic 05 showed that the AUC of LR on md+age is FLAT in C
(0.786-0.788 for C from 1e-4 to 10), whereas LRcv (C chosen fold by fold) gives
0.739 in pooled AUC. The probable cause is a POOLING artefact: when C changes
from one fold to another, the fold scores are not on the same scale, and the
AUC computed on the pooled predictions drops. This script checks this and
provides a clean comparison.

It produces:
  1. For LR (C=1), LRcv and LR (fixed C 1e-3 / 1e-2): POOLED AUC and MEAN OF
     THE PER-FOLD AUCs (insensitive to the score scale from one fold to another).
  2. Paired AUC differences (same bootstrap draws as 03_revision.py)
     between each encoder probe and the PRE-SPECIFIED clinical baseline
     (LR, C=1): encoder+clinical - md+age+tds; encoder alone - md+age.
     Holm correction over the whole family.
No existing result is modified.

Usage (folder containing metadata.csv, features_regional.csv, features_deep_*.npy):
    python 06_tuned_probe.py > tuned_probe_output.txt 2>&1
Output: results_tuned_probe_auc.csv, results_tuned_probe_diff.csv
"""
import glob, os, warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings('ignore')

TARGET, SEED, N_SPLITS, N_BOOT, SPLIT_AT = 'prog5', 42, 5, 2000, 300

meta = pd.read_csv('metadata.csv')
y = meta[TARGET].values.astype(int)
meta['num'] = meta.file.str.extract(r'(\d+)').astype(int)
is_test = (meta.num > SPLIT_AT).values
n = len(meta)
R = pd.read_csv('features_regional.csv').values
AGE_MD = meta[['md', 'age']].values
CLIN = meta[['md', 'age', 'tds_mean', 'tds_min']].values

SETS = {'md+age': AGE_MD, 'md+age+tds': CLIN, 'rnflt+clinical': np.hstack([R, CLIN])}
DEEP = []
for f in sorted(glob.glob('features_deep_*.npy')):
    nm = os.path.basename(f).replace('features_deep_', '').replace('.npy', '')
    X = np.load(f)
    if len(X) != n:
        continue
    SETS[f'deep_{nm}'] = X
    SETS[f'deep_{nm}+clinical'] = np.hstack([X, CLIN])
    DEEP += [f'deep_{nm}', f'deep_{nm}+clinical']

def lr(C):
    return lambda: make_pipeline(StandardScaler(),
                                 LogisticRegression(C=C, class_weight='balanced', max_iter=3000))
def lrcv():
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return make_pipeline(StandardScaler(),
                         LogisticRegressionCV(Cs=[1e-4, 1e-3, 1e-2, 1e-1, 1.0], cv=inner,
                                              scoring='roc_auc', class_weight='balanced',
                                              max_iter=3000, n_jobs=-1))
VARIANTS = {'LR_C1': lr(1.0), 'LR_C0.001': lr(1e-3), 'LR_C0.01': lr(1e-2), 'LRcv': lrcv}

def fast_auc(yt, s):
    r = rankdata(s); n1 = yt.sum(); n0 = len(yt) - n1
    return (r[yt == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

# same bootstrap draws as 03_revision.py (CV first, then test)
rng = np.random.default_rng(SEED)
IDX_CV = rng.integers(0, n, size=(N_BOOT, n))
n_te = int(is_test.sum())
IDX_TE = rng.integers(0, n_te, size=(N_BOOT, n_te))
y_te = y[is_test]

def boot_auc(yt, s, IDX):
    out = np.full(len(IDX), np.nan)
    for i, ix in enumerate(IDX):
        yb = yt[ix]
        if yb.min() != yb.max():
            out[i] = fast_auc(yb, s[ix])
    return out

def boot_p(d):
    d = d[~np.isnan(d)]; b = len(d)
    lo = (np.sum(d <= 0) + 1) / (b + 1); hi = (np.sum(d >= 0) + 1) / (b + 1)
    return float(min(1.0, 2 * min(lo, hi)))

def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i])); adj[i] = run
    return adj

def run(make, X):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(n); fold_auc = []
    for tr, te in skf.split(X, y):
        c = make(); c.fit(X[tr], y[tr]); s = c.predict_proba(X[te])[:, 1]
        oof[te] = s; fold_auc.append(fast_auc(y[te], s))
    c = make(); c.fit(X[~is_test], y[~is_test])
    hold = c.predict_proba(X[is_test])[:, 1]
    return oof, hold, np.array(fold_auc)

PRED, rows = {}, []
print('Pooled AUC vs mean of the per-fold AUCs (5-fold CV)\n')
print(f'{"representation":40s}{"model":11s}{"pooled":>8s}{"fold mean":>10s}{"gap":>8s}{"test":>8s}')
need = ['md+age', 'md+age+tds', 'rnflt+clinical'] + DEEP
for rname in need:
    X = SETS[rname]
    for vname, make in VARIANTS.items():
        # LR_C1 on md+age and md+age+tds = baselines; fixed C 1e-3/1e-2 are mainly useful for the encoders
        if vname in ('LR_C0.001', 'LR_C0.01') and not rname.startswith('deep_'):
            continue
        oof, hold, fa = run(make, X)
        PRED[(vname, rname)] = (oof, hold)
        a_p, a_m, a_t = fast_auc(y, oof), fa.mean(), fast_auc(y_te, hold)
        rows.append({'representation': rname, 'dim': X.shape[1], 'model': vname,
                     'AUC_cv_pooled': a_p, 'AUC_cv_mean_of_folds': a_m,
                     'AUC_cv_fold_sd': fa.std(ddof=1), 'pooled_minus_mean': a_p - a_m,
                     'AUC_test': a_t})
        print(f'{rname:40s}{vname:11s}{a_p:8.3f}{a_m:10.3f}{a_p - a_m:+8.3f}{a_t:8.3f}')
pd.DataFrame(rows).to_csv('results_tuned_probe_auc.csv', index=False)

# ----- paired differences vs PRE-SPECIFIED baselines (LR, C=1)
print('\nPaired differences: encoder probe - pre-specified clinical baseline (LR, C=1)')
BOOT = {}
def bt(key, which):
    k = (key, which)
    if k not in BOOT:
        oof, hold = PRED[key]
        BOOT[k] = boot_auc(y, oof, IDX_CV) if which == 'cv' else boot_auc(y_te, hold, IDX_TE)
    return BOOT[k]

drows = []
for rname in DEEP:
    base = 'md+age+tds' if rname.endswith('+clinical') else 'md+age'
    for vname in ('LR_C1', 'LR_C0.001', 'LR_C0.01', 'LRcv'):
        if (vname, rname) not in PRED:
            continue
        for prot in ('cv', 'test'):
            d = bt((vname, rname), prot) - bt(('LR_C1', base), prot)
            ok = d[~np.isnan(d)]
            drows.append({'representation': rname, 'model': vname, 'baseline': f'LR_C1 {base}',
                          'protocol': prot, 'diff_AUC': float(np.mean(ok)),
                          'lo': float(np.percentile(ok, 2.5)), 'hi': float(np.percentile(ok, 97.5)),
                          'p_boot': boot_p(d)})
D = pd.DataFrame(drows)
D['p_holm'] = holm(D['p_boot'].values)
D['CI_excludes_0'] = (D['lo'] > 0) | (D['hi'] < 0)
D['significant_holm'] = D['p_holm'] < 0.05
D.to_csv('results_tuned_probe_diff.csv', index=False)
print(f'Family: {len(D)} comparisons; CI excluding 0: {int(D.CI_excludes_0.sum())}; '
      f'significant after Holm: {int(D.significant_holm.sum())}')
for _, r in D.iterrows():
    print(f'  {r.representation:38s}{r.model:11s}[{r.protocol:4s}] {r.diff_AUC:+.3f} '
          f'[{r.lo:+.3f},{r.hi:+.3f}]  p={r.p_boot:.3f}  p_holm={r.p_holm:.3f}')
print('\nFiles: results_tuned_probe_auc.csv, results_tuned_probe_diff.csv')
