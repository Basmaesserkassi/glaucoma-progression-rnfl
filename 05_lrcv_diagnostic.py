#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STEP 5 - Diagnostic of the logistic regression with a chosen penalty (LRcv)
===========================================================================
Question: why does LRcv give, for md+age, a lower AUC (0.739) than LR with
fixed C (0.788)?

This script changes NO existing result. It produces two tables:
  1. AUC (5-fold CV, same folds as 03_revision.py) of the LR for each FIXED
     value of C: the "regularisation curve" of each representation.
  2. For LRcv: the value of C chosen in each of the 5 outer folds.

Usage (from the folder that contains metadata.csv):
    python 05_lrcv_diagnostic.py > lrcv_diagnostic.txt 2>&1
Output: results_lrcv_diagnostic.csv, results_lrcv_chosen_C.csv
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

TARGET, SEED, N_SPLITS = 'prog5', 42, 5
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]      # 10: outside the LRcv grid, for reference
CV_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]           # LRcv grid (identical to 03_revision.py)

meta = pd.read_csv('metadata.csv')
y = meta[TARGET].values.astype(int)
R = pd.read_csv('features_regional.csv').values
CLIN = meta[['md', 'age', 'tds_mean', 'tds_min']].values

SETS = {
    'md': meta[['md']].values,
    'md+age': meta[['md', 'age']].values,
    'md+age+tds': CLIN,
    'rnflt': R,
    'rnflt+clinical': np.hstack([R, CLIN]),
}
for f in sorted(glob.glob('features_deep_*.npy')):
    nm = os.path.basename(f).replace('features_deep_', '').replace('.npy', '')
    X = np.load(f)
    if len(X) == len(meta):
        SETS[f'deep_{nm}'] = X
        SETS[f'deep_{nm}+clinical'] = np.hstack([X, CLIN])

def auc(yt, s):
    r = rankdata(s)
    n1 = yt.sum(); n0 = len(yt) - n1
    return (r[yt == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def folds():
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

rows, chosen = [], []
print('CV AUC (pooled OOF) of the L2 LR at FIXED C, by representation\n')
print(f'{"representation":42s}' + ''.join(f'C={c:<8g}' for c in C_GRID))
for rname, X in SETS.items():
    res = []
    for C in C_GRID:
        oof = np.zeros(len(y))
        for tr, te in folds().split(X, y):
            m = make_pipeline(StandardScaler(),
                              LogisticRegression(C=C, class_weight='balanced', max_iter=3000))
            m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
        a = auc(y, oof); res.append(a)
        rows.append({'representation': rname, 'dim': X.shape[1], 'C': C, 'AUC_cv': a})
    print(f'{rname:42s}' + ''.join(f'{a:<10.3f}' for a in res))

    # C chosen by LRcv in each outer fold
    cs = []
    for k, (tr, te) in enumerate(folds().split(X, y)):
        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        m = make_pipeline(StandardScaler(),
                          LogisticRegressionCV(Cs=CV_GRID, cv=inner, scoring='roc_auc',
                                               class_weight='balanced', max_iter=3000, n_jobs=-1))
        m.fit(X[tr], y[tr])
        c = float(m.steps[-1][1].C_[0])
        cs.append(c)
        chosen.append({'representation': rname, 'outer_fold': k + 1, 'C_chosen': c})
    print(f'{"":42s}  C chosen by LRcv, folds 1-5: {cs}')

pd.DataFrame(rows).to_csv('results_lrcv_diagnostic.csv', index=False)
pd.DataFrame(chosen).to_csv('results_lrcv_chosen_C.csv', index=False)
print('\nFiles: results_lrcv_diagnostic.csv, results_lrcv_chosen_C.csv')
