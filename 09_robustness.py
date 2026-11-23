#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09_robustness.py : analyses de robustesse pour la revision (JDIM-D-26-03349)
===========================================================================
Repond a deux faiblesses identifiees :

  A. SENSIBILITE A LA GRAINE DE VALIDATION CROISEE
     Les resultats principaux utilisent un seul decoupage (seed 42).
     Ici : 20 repetitions de la CV stratifiee a 5 plis (graines 1000-1019),
     memes modeles et memes hyperparametres que 03_revision.py (rien n'est ajuste).
     On rapporte, pour chaque comparaison, la distribution des differences d'AUC
     poolees out-of-fold sur les 20 repetitions.

  B. PRECISION STATISTIQUE
     A partir du bootstrap apparie (memes tirages que 03_revision.py, seed 42,
     B = 2000) : erreur-type de la difference, plus petite difference detectable
     (approximation 80 % de puissance : 2,8 x ET) et position de l'IC a 95 %
     par rapport a des marges choisies APRES coup (0,03 ; 0,05 ; 0,10).
     Ces marges ne sont PAS un test d'equivalence pre-specifie : elles servent
     seulement a decrire ce que l'IC permet d'exclure.

Entrees  : metadata.csv, features_regional.csv (memes fichiers que 03_revision.py)
Sorties  : results_repeated_cv.csv   (une ligne par repetition x modele x representation)
           results_repeated_cv_summary.csv
           results_precision.csv
Usage    : python 09_robustness.py > robustness_output.txt 2>&1
Duree    : quelques minutes (RF et GBM x 20 repetitions)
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
SEED = 42                    # graine de l'analyse principale
N_SPLITS = 5
N_REPEATS = 20
REPEAT_SEEDS = list(range(1000, 1000 + N_REPEATS))
N_BOOT = 2000
SPLIT_AT = 300
MARGINS = (0.03, 0.05, 0.10)

meta = pd.read_csv('metadata.csv')
y = meta[TARGET].values.astype(int)
meta['num'] = meta.file.str.extract(r'(\d+)').astype(int)
is_test = (meta.num > SPLIT_AT).values
n = len(meta)
assert meta.file.is_unique
RDF = pd.read_csv('features_regional.csv')
assert len(RDF) == n and RDF.shape[1] == 27
R = RDF.values
AGE_MD = meta[['md', 'age']].values
CLIN = meta[['md', 'age', 'tds_mean', 'tds_min']].values
SETS = {
    'md+age':         AGE_MD,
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


def oof_pred(make, X, seed):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        c = make(); c.fit(X[tr], y[tr]); oof[te] = score(c, X[te])
    return oof


DIFFS = [('rnflt+clinical', 'md+age+tds', 'primary'),
         ('rnflt+age', 'md+age', 'R4-d: imaging without MD vs MD+age'),
         ('rnflt+clinical', 'md+age', 'imaging+clinical vs MD+age')]

# ----------------------------------------------------------------------
# A. CV repetee
# ----------------------------------------------------------------------
print(f'Patients {n}, positifs {y.sum()}. A. {N_REPEATS} repetitions de la CV 5 plis...')
rows = []
for model_name, make in MODELS.items():
    for rep_i, seed in enumerate([SEED] + REPEAT_SEEDS):
        aucs = {}
        for rname, X in SETS.items():
            aucs[rname] = fast_auc(y, oof_pred(make, X, seed))
        row = {'model': model_name, 'seed': seed,
               'is_main_seed': seed == SEED}
        for rname, a in aucs.items():
            row[f'AUC {rname}'] = a
        for a_, b_, _ in DIFFS:
            row[f'diff {a_} - {b_}'] = aucs[a_] - aucs[b_]
        rows.append(row)
    print(f'   {model_name} termine')
rep = pd.DataFrame(rows)
rep.to_csv('results_repeated_cv.csv', index=False)

summ = []
for model_name in MODELS:
    sub = rep[(rep.model == model_name) & (~rep.is_main_seed)]
    main = rep[(rep.model == model_name) & (rep.is_main_seed)].iloc[0]
    for a_, b_, lab in DIFFS:
        c = f'diff {a_} - {b_}'
        v = sub[c].values
        summ.append({'model': model_name, 'comparison': f'{a_} - {b_}', 'label': lab,
                     'seed42': main[c], 'mean_20': v.mean(), 'sd_20': v.std(ddof=1),
                     'min_20': v.min(), 'max_20': v.max(),
                     'n_positive_of_20': int((v > 0).sum())})
    for rname in SETS:
        v = sub[f'AUC {rname}'].values
        summ.append({'model': model_name, 'comparison': f'AUC {rname}', 'label': 'AUC',
                     'seed42': main[f'AUC {rname}'], 'mean_20': v.mean(),
                     'sd_20': v.std(ddof=1), 'min_20': v.min(), 'max_20': v.max(),
                     'n_positive_of_20': np.nan})
summ = pd.DataFrame(summ)
summ.to_csv('results_repeated_cv_summary.csv', index=False)
print('\nSynthese des 20 repetitions (differences d\'AUC) :')
print(summ[summ.label != 'AUC'].round(4).to_string(index=False))

# ----------------------------------------------------------------------
# B. Precision (bootstrap apparie, seed 42, meme schema de tirage que 03_revision.py)
# ----------------------------------------------------------------------
print('\nB. Precision statistique (LR, seed 42, B = 2000)...')
rng = np.random.default_rng(SEED)
IDX_CV = rng.integers(0, n, size=(N_BOOT, n))
n_te = int(is_test.sum())
IDX_TE = rng.integers(0, n_te, size=(N_BOOT, n_te))
y_te = y[is_test]


def boot_diff(sa, sb, yt, IDX):
    d = []
    for ix in IDX:
        yb = yt[ix]
        if yb.min() == yb.max():
            d.append(np.nan); continue
        d.append(fast_auc(yb, sa[ix]) - fast_auc(yb, sb[ix]))
    return np.array(d)


prec = []
for model_name in ['LR']:
    make = MODELS[model_name]
    oof, hold = {}, {}
    for rname, X in SETS.items():
        oof[rname] = oof_pred(make, X, SEED)
        c = make(); c.fit(X[~is_test], y[~is_test]); hold[rname] = score(c, X[is_test])
    for a_, b_, lab in DIFFS:
        for prot, sa, sb, yt, IDX in (('CV', oof[a_], oof[b_], y, IDX_CV),
                                      ('test', hold[a_], hold[b_], y_te, IDX_TE)):
            d = boot_diff(sa, sb, yt, IDX); d = d[~np.isnan(d)]
            est = fast_auc(yt, sa) - fast_auc(yt, sb)
            lo, hi = np.percentile(d, [2.5, 97.5])
            se = d.std(ddof=1)
            r = {'model': model_name, 'comparison': f'{a_} - {b_}', 'label': lab,
                 'protocol': prot, 'estimate': est, 'ci_low': lo, 'ci_high': hi,
                 'SE': se, 'min_detectable_diff_80pct_power': 2.8 * se,
                 'largest_abs_bound': max(abs(lo), abs(hi))}
            for m in MARGINS:
                r[f'CI inside +/-{m:.2f}'] = bool(lo > -m and hi < m)
            prec.append(r)
prec = pd.DataFrame(prec)
prec.to_csv('results_precision.csv', index=False)
print(prec.round(4).to_string(index=False))
print('\nTermine : results_repeated_cv.csv, results_repeated_cv_summary.csv, results_precision.csv')
