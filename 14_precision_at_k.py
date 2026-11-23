#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
14_precision_at_k.py : l'imagerie aide-t-elle "en haut du classement" ? (precision@k)
==================================================================================
Question. Au seuil "prevalence" (13_threshold_metrics.py), le MCC en CV est plus eleve avec
l'imagerie (+0.088 [0.021, 0.155]) alors que l'AUROC et l'AUPRC ne bougent pas. On regarde la
precision (PPV) et la sensibilite quand on signale les k patients au score le plus eleve, pour
plusieurs fractions de patients signales f = 10, 15, ..., 50 % (k = round(f x n)).
Comparaison primaire : LR rnflt+clinical - md+age+tds ; memes plis, memes tirages bootstrap
(meme generateur, meme ordre : IDX_CV puis IDX_TE) que 03_revision.py. Predictions fixes,
non ré-ajustees. IC 95 % percentile, B = 2000, descriptif (pas de p-value, pas de correction).
Sorties : results_precision_at_k.csv, precision_at_k.png
Usage   : python 14_precision_at_k.py > precision_at_k_output.txt 2>&1
"""
import warnings
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings('ignore')
TARGET, SEED, N_SPLITS, N_BOOT, SPLIT_AT = 'prog5', 42, 5, 2000, 300
meta = pd.read_csv('metadata.csv'); y = meta[TARGET].values.astype(int)
meta['num'] = meta.file.str.extract(r'(\d+)').astype(int)
is_test = (meta.num > SPLIT_AT).values; n = len(meta); n_te = int(is_test.sum()); y_te = y[is_test]
R = pd.read_csv('features_regional.csv').values
CLIN = meta[['md', 'age', 'tds_mean', 'tds_min']].values
SETS = {'rnflt+clinical': np.hstack([R, CLIN]), 'md+age+tds': CLIN}
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))

def run(X):
    oof = np.zeros(n)
    for tr, te in StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED).split(X, y):
        c = mk().fit(X[tr], y[tr]); oof[te] = c.predict_proba(X[te])[:, 1]
    c = mk().fit(X[~is_test], y[~is_test])
    return oof, c.predict_proba(X[is_test])[:, 1]

def fast_auc(yt, s):
    r = rankdata(s); n1 = yt.sum(); n0 = len(yt) - n1
    return (r[yt == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def ppv_at(yt, s, k):
    return yt[np.argsort(-rankdata(s, method='ordinal'))[:k]].mean()

rng = np.random.default_rng(SEED)
IDX_CV = rng.integers(0, n, size=(N_BOOT, n)); IDX_TE = rng.integers(0, n_te, size=(N_BOOT, n_te))
P = {k: run(X) for k, X in SETS.items()}
a_cv = fast_auc(y, P['rnflt+clinical'][0]) - fast_auc(y, P['md+age+tds'][0])
print(f'CONTROLE primaire AUC CV : {a_cv:+.3f} (attendu +0.001) -> {"OK" if abs(a_cv-0.001) < 6e-4 else "ECART"}')
FR = [0.10, 0.15, 0.20, 0.25, 0.292, 0.35, 0.40, 0.50]
rows = []
for prot, yt, IDX, ix_of in (('cv', y, IDX_CV, 0), ('test', y_te, IDX_TE, 1)):
    sA, sB = P['rnflt+clinical'][ix_of], P['md+age+tds'][ix_of]
    N = len(yt)
    for f in FR:
        k = int(round(f * N))
        pa, pb = ppv_at(yt, sA, k), ppv_at(yt, sB, k)
        # bootstrap apparie : sur chaque re-echantillon, k = round(f x N) ; les k plus hauts scores du re-echantillon
        d = np.empty(len(IDX)); d[:] = np.nan
        for i, ix in enumerate(IDX):
            yb = yt[ix]
            if yb.min() == yb.max(): continue
            d[i] = ppv_at(yb, sA[ix], k) - ppv_at(yb, sB[ix], k)
        d = d[~np.isnan(d)]
        rows.append({'protocol': prot, 'frac_flagged': f, 'k': k, 'ppv_img': pa, 'ppv_clin': pb, 'diff': pa - pb,
                     'ci_lo': np.percentile(d, 2.5), 'ci_hi': np.percentile(d, 97.5),
                     'tp_img': int(round(pa * k)), 'tp_clin': int(round(pb * k))})
res = pd.DataFrame(rows); res.to_csv('results_precision_at_k.csv', index=False)
pd.set_option('display.width', 200)
print(res.round(3).to_string(index=False))
print(f"\nIC excluant 0 : CV {int(((res.protocol=='cv') & ((res.ci_lo>0)|(res.ci_hi<0))).sum())}/{len(FR)}, "
      f"test {int(((res.protocol=='test') & ((res.ci_lo>0)|(res.ci_hi<0))).sum())}/{len(FR)}")
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for a, prot in zip(ax, ('cv', 'test')):
        r = res[res.protocol == prot]
        a.plot(r.frac_flagged * 100, r.ppv_img, 'o-', label='27 RNFL descriptors + clinical (4 variables)'); a.plot(r.frac_flagged * 100, r.ppv_clin, 's--', label='Clinical variables only (4 variables)')
        a.axhline(y.mean() if prot == 'cv' else y_te.mean(), color='grey', ls=':', label='Prevalence')
        a.set_title({'cv': 'Cross-validation (n = 493)', 'test': 'Official test partition (n = 197)'}[prot]); a.set_xlabel('% of patients flagged (highest scores)')
    ax[0].set_ylabel('Precision (PPV)'); ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig('precision_at_k.png', dpi=200)
    print('precision_at_k.png ecrit')
except Exception as e:
    print('figure non produite :', e)
