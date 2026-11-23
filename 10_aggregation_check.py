#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10_aggregation_check.py : l'AUC poolee depend-elle de la methode d'agregation ?
===========================================================================
Compare, pour les quatre modeles a hyperparametres FIXES (LR, GBM, RF, SVM)
et les representations principales, deux facons d'agreger la CV 5 plis :

  (1) AUC POOLEE      : AUC calculee sur les predictions out-of-fold reunies
                        (methode de l'analyse principale)
  (2) MOYENNE PAR PLI : moyenne des 5 AUC calculees separement dans chaque pli

et ceci (a) pour la graine 42 de l'analyse principale, (b) pour 20 graines
supplementaires (memes graines que 09_robustness.py : 1000-1019).

Pour la graine 42, un bootstrap des patients A L'INTERIEUR de chaque pli
(2000 tirages, graine 42) donne un IC de la difference de moyennes par pli.

Entrees : metadata.csv, features_regional.csv
Sorties : results_aggregation.csv          (graine x modele x representation)
          results_aggregation_summary.csv  (pooled vs moyenne par pli, differences)
          results_aggregation_boot.csv     (IC bootstrap, graine 42)
Usage   : python 10_aggregation_check.py > aggregation_output.txt 2>&1
Duree   : environ 10 minutes
"""
import warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings('ignore')

TARGET = 'prog5'
SEED = 42
N_SPLITS = 5
REPEAT_SEEDS = list(range(1000, 1020))
N_BOOT = 2000

meta = pd.read_csv('metadata.csv')
y = meta[TARGET].values.astype(int)
n = len(meta)
RDF = pd.read_csv('features_regional.csv')
assert len(RDF) == n and RDF.shape[1] == 27
R = RDF.values
CLIN = meta[['md', 'age', 'tds_mean', 'tds_min']].values
SETS = {
    'md+age':         meta[['md', 'age']].values,
    'md+age+tds':     CLIN,
    'rnflt+age':      np.hstack([R, meta[['age']].values]),
    'rnflt+clinical': np.hstack([R, CLIN]),
}


def make_lr():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))
def make_gbm():
    return GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                      max_depth=2, subsample=0.8, random_state=SEED)
def make_rf():
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                                  class_weight='balanced_subsample',
                                  n_jobs=-1, random_state=SEED)
def make_svm():
    return make_pipeline(StandardScaler(),
                         SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced'))
MODELS = {'LR': make_lr, 'GBM': make_gbm, 'RF': make_rf, 'SVM': make_svm}


def score(clf, X):
    last = clf.steps[-1][1] if hasattr(clf, 'steps') else clf
    if isinstance(last, SVC):
        return clf.decision_function(X)
    return clf.predict_proba(X)[:, 1]


def fast_auc(yt, s):
    r = rankdata(s)
    n1 = yt.sum(); n0 = len(yt) - n1
    return (r[yt == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def oof_and_folds(make, X, seed):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.zeros(n); fold = np.zeros(n, dtype=int)
    for k, (tr, te) in enumerate(skf.split(X, y)):
        c = make(); c.fit(X[tr], y[tr]); oof[te] = score(c, X[te]); fold[te] = k
    return oof, fold


def fold_mean_auc(s, fold):
    return float(np.mean([fast_auc(y[fold == k], s[fold == k]) for k in range(N_SPLITS)]))


DIFFS = [('rnflt+clinical', 'md+age+tds', 'primary'),
         ('rnflt+age', 'md+age', 'R4-d')]

rows = []
store42 = {}
print('Calcul (graine 42 + 20 repetitions)...')
for mname, make in MODELS.items():
    for seed in [SEED] + REPEAT_SEEDS:
        for rname, X in SETS.items():
            oof, fold = oof_and_folds(make, X, seed)
            rows.append({'model': mname, 'seed': seed, 'representation': rname,
                         'AUC_pooled': fast_auc(y, oof),
                         'AUC_fold_mean': fold_mean_auc(oof, fold)})
            if seed == SEED:
                store42[(mname, rname)] = (oof, fold)
    print('   ', mname, 'termine', flush=True)
df = pd.DataFrame(rows)
df.to_csv('results_aggregation.csv', index=False)

# ----------------------------------------------------------------------
# Synthese : AUC et differences, graine 42 et moyenne des 20 repetitions
# ----------------------------------------------------------------------
summ = []
for mname in MODELS:
    d = df[df.model == mname]
    for rname in SETS:
        a = d[d.representation == rname]
        s42 = a[a.seed == SEED].iloc[0]; rep = a[a.seed != SEED]
        summ.append({'model': mname, 'item': rname, 'kind': 'AUC',
                     'pooled_seed42': s42.AUC_pooled, 'foldmean_seed42': s42.AUC_fold_mean,
                     'pooled_mean20': rep.AUC_pooled.mean(),
                     'foldmean_mean20': rep.AUC_fold_mean.mean()})
    for a_, b_, lab in DIFFS:
        pa = d[d.representation == a_].set_index('seed'); pb = d[d.representation == b_].set_index('seed')
        dp = pa.AUC_pooled - pb.AUC_pooled; dm = pa.AUC_fold_mean - pb.AUC_fold_mean
        summ.append({'model': mname, 'item': f'{a_} - {b_}', 'kind': 'difference:' + lab,
                     'pooled_seed42': dp[SEED], 'foldmean_seed42': dm[SEED],
                     'pooled_mean20': dp.drop(SEED).mean(),
                     'foldmean_mean20': dm.drop(SEED).mean()})
summ = pd.DataFrame(summ)
summ.to_csv('results_aggregation_summary.csv', index=False)
print('\nSynthese (AUC poolee vs moyenne par pli) :')
print(summ.round(4).to_string(index=False))

# ----------------------------------------------------------------------
# Bootstrap des patients dans chaque pli (graine 42) : IC de la difference
# de moyennes par pli
# ----------------------------------------------------------------------
rng = np.random.default_rng(SEED)
boot_rows = []
for mname in MODELS:
    for a_, b_, lab in DIFFS:
        oa, fold = store42[(mname, a_)]; ob, _ = store42[(mname, b_)]
        idx_by_fold = [np.where(fold == k)[0] for k in range(N_SPLITS)]
        diffs = []
        for _ in range(N_BOOT):
            v = []
            ok = True
            for ix in idx_by_fold:
                j = rng.choice(ix, size=len(ix), replace=True)
                yb = y[j]
                if yb.min() == yb.max():
                    ok = False; break
                v.append(fast_auc(yb, oa[j]) - fast_auc(yb, ob[j]))
            if ok:
                diffs.append(np.mean(v))
        diffs = np.array(diffs)
        est = np.mean([fast_auc(y[idx], oa[idx]) - fast_auc(y[idx], ob[idx]) for idx in idx_by_fold])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        boot_rows.append({'model': mname, 'comparison': f'{a_} - {b_}', 'label': lab,
                          'foldmean_difference': est, 'ci_low': lo, 'ci_high': hi,
                          'n_boot_valid': len(diffs)})
boot = pd.DataFrame(boot_rows)
boot.to_csv('results_aggregation_boot.csv', index=False)
print('\nIC bootstrap (patients reechantillonnes dans chaque pli) de la difference de moyennes par pli :')
print(boot.round(4).to_string(index=False))
print('\nTermine : results_aggregation.csv, results_aggregation_summary.csv, results_aggregation_boot.csv')
