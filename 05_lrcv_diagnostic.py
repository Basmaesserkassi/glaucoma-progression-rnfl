#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ETAPE 5 - Diagnostic de la regression logistique a penalisation choisie (LRcv)
==============================================================================
Question : pourquoi LRcv donne-t-il, pour md+age, une AUC (0.739) plus basse
que LR a C fixe (0.788) ?

Ce script ne change AUCUN resultat existant. Il produit deux tableaux :
  1. AUC (CV 5 plis, memes plis que 03_revision.py) de la LR pour chaque valeur
     FIXE de C : c'est la "courbe de regularisation" de chaque representation.
  2. Pour LRcv : la valeur de C choisie dans chacun des 5 plis externes.

Usage (depuis le dossier qui contient metadata.csv) :
    python 05_lrcv_diagnostic.py > lrcv_diagnostic.txt 2>&1
Sortie : results_lrcv_diagnostic.csv, results_lrcv_chosen_C.csv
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
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]      # 10 : hors grille de LRcv, pour reference
CV_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]           # grille de LRcv (identique a 03_revision.py)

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
print('AUC CV (OOF poolee) de la LR L2 a C FIXE, par representation\n')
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

    # C choisi par LRcv dans chaque pli externe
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
    print(f'{"":42s}  C choisi par LRcv, plis 1-5 : {cs}')

pd.DataFrame(rows).to_csv('results_lrcv_diagnostic.csv', index=False)
pd.DataFrame(chosen).to_csv('results_lrcv_chosen_C.csv', index=False)
print('\nFichiers : results_lrcv_diagnostic.csv, results_lrcv_chosen_C.csv')
