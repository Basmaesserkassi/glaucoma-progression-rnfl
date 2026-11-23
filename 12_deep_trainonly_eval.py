#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
12_deep_trainonly_eval.py : sondes linéaires des encodeurs avec normalisation train-only
========================================================================================
Compare trois façons de normaliser les cartes avant les encodeurs gelés :

  trainonly : constantes (moyenne, ecart-type des pixels) calculees sur l'entrainement
              seulement (train officiel pour le test ; 4 plis d'entrainement pour chaque pli
              de la CV). Features produites par 11_extract_deep_trainonly.py.
              -> ANALYSE PRINCIPALE pour les encodeurs (choix fait en reponse a la revue,
                 pas a priori).
  percarte  : standardisation carte par carte (aucune distribution d'autres patients ;
              supprime l'epaisseur absolue). Sensibilite.
  global    : constantes calculees sur les 493 cartes, test compris (analyse d'origine).
              Analyse secondaire ; limite : utilise la distribution du test (sans labels).

Modeles : LR (C = 1, pre-fixe) et LRcv (C choisi par CV interne, EXPLORATOIRE : IC seulement).
Mêmes folds (StratifiedKFold 5, shuffle, graine 42) et mêmes tirages bootstrap que
03_revision.py (memes graines, meme ordre de generation), donc les resultats 'global'
doivent reproduire ceux de 03.

Sorties :
  results_deep_trainonly.csv           AUC (CV poolee, CV moyenne par pli, test) avec IC
  results_deep_trainonly_diff.csv      differences appariees vs baseline clinique LR (C=1)
                                       p bootstrap + Holm (dans chaque variante, LR seulement)
  results_deep_variant_contrast.csv    trainonly - global et trainonly - percarte (descriptif)
Usage : python 12_deep_trainonly_eval.py > deep_trainonly_output.txt 2>&1
Pré-requis : metadata.csv, features_deep_<enc>_global.npy, features_deep_<enc>_percarte.npy,
             deep_trainonly/ et deep_trainonly_folds.csv (produits par 11_...)
"""
import os, warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings('ignore')

TARGET, SEED, N_SPLITS = 'prog5', 42, 5
N_BOOT, N_BOOT_P, SPLIT_AT = 2000, 20000, 300
ENCODERS = ['resnet50', 'dinov2_vits14']
VARIANTS = ['trainonly', 'percarte', 'global']
D = os.environ.get('DEEP_DIR', 'deep_trainonly')

# ----------------------------------------------------------------------
# Donnees
# ----------------------------------------------------------------------
meta = pd.read_csv('metadata.csv')
y = meta[TARGET].values.astype(int)
meta['num'] = meta.file.str.extract(r'(\d+)').astype(int)
is_test = (meta.num > SPLIT_AT).values
n = len(meta)
CLIN = meta[['md', 'age', 'tds_mean', 'tds_min']].values
AGE_MD = meta[['md', 'age']].values
n_te = int(is_test.sum())
y_te = y[is_test]
print(f'Patients {n}, positifs {y.sum()}, train {int((~is_test).sum())}, test {n_te}')

folds = list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
             .split(np.zeros((n, 1)), y))
fold_id = np.zeros(n, dtype=int)
for k, (tr, te) in enumerate(folds):
    fold_id[te] = k
ff = pd.read_csv('deep_trainonly_folds.csv')
assert list(ff.file) == list(meta.file) and (ff.fold.values == fold_id).all(), \
    'les plis de 11_extract_deep_trainonly.py ne correspondent pas a ceux de ce script'
print('CONTROLE : plis identiques a ceux utilises pour les constantes -> OK')


def make_lr():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))


def make_lrcv():
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return make_pipeline(StandardScaler(),
                         LogisticRegressionCV(Cs=[1e-4, 1e-3, 1e-2, 1e-1, 1.0], cv=inner,
                                              scoring='roc_auc', class_weight='balanced',
                                              max_iter=3000, n_jobs=-1))


MODELS = {'LR': make_lr, 'LRcv': make_lrcv}


def fast_auc(yt, s):
    r = rankdata(s); n1 = yt.sum(); n0 = len(yt) - n1
    return (r[yt == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def evaluate(make, getX):
    """getX(key) -> matrice de conception ; key = numero de pli (CV) ou 'train' (test officiel)."""
    oof = np.zeros(n)
    for k, (tr, te) in enumerate(folds):
        X = getX(k)
        c = make(); c.fit(X[tr], y[tr]); oof[te] = c.predict_proba(X[te])[:, 1]
    X = getX('train')
    c = make(); c.fit(X[~is_test], y[~is_test])
    return oof, c.predict_proba(X[is_test])[:, 1]


# memes tirages que 03_revision.py (memes graine et ordre de generation)
rng = np.random.default_rng(SEED)
IDX_CV = rng.integers(0, n, size=(N_BOOT, n))
IDX_TE = rng.integers(0, n_te, size=(N_BOOT, n_te))
IDX_P_CV = rng.integers(0, n, size=(N_BOOT_P, n))
IDX_P_TE = rng.integers(0, n_te, size=(N_BOOT_P, n_te))
IDX = {('cv', 'ci'): IDX_CV, ('test', 'ci'): IDX_TE, ('cv', 'p'): IDX_P_CV, ('test', 'p'): IDX_P_TE}


def boot_auc(yt, s, I):
    out = np.full(len(I), np.nan)
    for i, ix in enumerate(I):
        yb = yt[ix]
        if yb.min() != yb.max():
            out[i] = fast_auc(yb, s[ix])
    return out


def ci(v):
    v = v[~np.isnan(v)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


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


# ----------------------------------------------------------------------
# Predictions : baselines cliniques (LR C=1) + sondes d'encodeurs
# ----------------------------------------------------------------------
PRED = {}       # (model, rep) -> (oof, hold)
FOLDMEAN = {}
REPS = []       # (variant, enc, rep_name, with_clinical)


def store(model, rep, oof, hold):
    PRED[(model, rep)] = (oof, hold)
    FOLDMEAN[(model, rep)] = float(np.mean([fast_auc(y[te], oof[te]) for _, te in folds]))


for nm, X in (('md+age', AGE_MD), ('md+age+tds', CLIN)):
    store('LR', nm, *evaluate(make_lr, lambda key, X=X: X))
base_chk = (fast_auc(y, PRED[('LR', 'md+age')][0]), fast_auc(y_te, PRED[('LR', 'md+age')][1]))
ok = abs(base_chk[0] - 0.788) < 0.0015 and abs(base_chk[1] - 0.801) < 0.0015
print(f'CONTROLE ancrage : LR md+age CV = {base_chk[0]:.3f} (0.788), test = {base_chk[1]:.3f} (0.801) '
      f'-> {"OK" if ok else "ECART : ne pas utiliser les sorties"}')


def provider(variant, enc):
    if variant == 'trainonly':
        mats = {k: np.load(os.path.join(D, f'{enc}_fold{k}.npy')) for k in range(N_SPLITS)}
        mats['train'] = np.load(os.path.join(D, f'{enc}_train.npy'))
        for v in mats.values():
            assert len(v) == n
        return lambda key: mats[key]
    X = np.load(f'features_deep_{enc}_{variant}.npy')
    assert len(X) == n
    return lambda key: X


print('\nEntrainement et evaluation des sondes...')
for variant in VARIANTS:
    for enc in ENCODERS:
        get = provider(variant, enc)
        for clin in (False, True):
            rep = f'{enc}_{variant}' + ('+clinical' if clin else '')
            gx = (lambda key, get=get, clin=clin: np.hstack([get(key), CLIN]) if clin else get(key))
            REPS.append((variant, enc, rep, clin))
            for mname, make in MODELS.items():
                store(mname, rep, *evaluate(make, gx))
            print(f'   {rep:42} LR CV {fast_auc(y, PRED[("LR", rep)][0]):.3f}   '
                  f'LRcv CV {fast_auc(y, PRED[("LRcv", rep)][0]):.3f}', flush=True)

# ----------------------------------------------------------------------
# Controle de reproductibilite vs 03 (variante 'global')
# ----------------------------------------------------------------------
if os.path.exists('results_revision.csv'):
    old = pd.read_csv('results_revision.csv')
    mx = 0.0; found = 0
    for enc in ENCODERS:
        for suffix in ('', '+clinical'):
            o = old[(old.model == 'LR') & (old.representation == f'deep_{enc}_global{suffix}')]
            if len(o):
                found += 1
                mx = max(mx, abs(float(o.AUC_cv.iloc[0]) -
                                 fast_auc(y, PRED[('LR', f'{enc}_global{suffix}')][0])))
    print(f'CONTROLE reproduction de 03 (global, LR, CV) : {found} representations, '
          f'ecart max {mx:.4f} -> {"OK" if mx < 0.002 else "ECART : verifier"}')

# ----------------------------------------------------------------------
# Table des AUC
# ----------------------------------------------------------------------
BOOTCI = {}


def bci(model, rep, prot):
    key = (model, rep, prot)
    if key not in BOOTCI:
        o, h = PRED[(model, rep)]
        BOOTCI[key] = boot_auc(y, o, IDX[('cv', 'ci')]) if prot == 'cv' else \
            boot_auc(y_te, h, IDX[('test', 'ci')])
    return BOOTCI[key]


arows = []
for model in MODELS:
    for variant, enc, rep, clin in REPS:
        o, h = PRED[(model, rep)]
        lc, hc = ci(bci(model, rep, 'cv')); lt, ht = ci(bci(model, rep, 'test'))
        arows.append({'variant': variant, 'encoder': enc, 'with_clinical': clin, 'model': model,
                      'representation': rep, 'AUC_cv_pooled': fast_auc(y, o), 'cv_lo': lc, 'cv_hi': hc,
                      'AUC_cv_foldmean': FOLDMEAN[(model, rep)],
                      'AUC_test': fast_auc(y_te, h), 'test_lo': lt, 'test_hi': ht})
auc = pd.DataFrame(arows)
auc.to_csv('results_deep_trainonly.csv', index=False)

# ----------------------------------------------------------------------
# Differences appariees vs baseline clinique LR (C=1)
# ----------------------------------------------------------------------
BOOTP = {}


def bp(model, rep, prot):
    key = (model, rep, prot)
    if key not in BOOTP:
        o, h = PRED[(model, rep)]
        BOOTP[key] = boot_auc(y, o, IDX[('cv', 'p')]) if prot == 'cv' else \
            boot_auc(y_te, h, IDX[('test', 'p')])
    return BOOTP[key]


drows = []
for variant, enc, rep, clin in REPS:
    base = 'md+age+tds' if clin else 'md+age'
    for model in MODELS:
        for prot in ('cv', 'test'):
            yy = y if prot == 'cv' else y_te; k = 0 if prot == 'cv' else 1
            obs = fast_auc(yy, PRED[(model, rep)][k]) - fast_auc(yy, PRED[('LR', base)][k])
            d = bci(model, rep, prot) - bci('LR', base, prot)
            lo, hi = ci(d)
            row = {'variant': variant, 'encoder': enc, 'A': rep, 'B': f'{base} (LR C=1)',
                   'model': model, 'protocol': prot, 'diff_AUC': obs, 'lo': lo, 'hi': hi,
                   'CI_excludes_0': bool(lo > 0 or hi < 0), 'p_boot': np.nan}
            if model == 'LR':
                row['p_boot'] = boot_p(bp('LR', rep, prot) - bp('LR', base, prot))
            drows.append(row)
dd = pd.DataFrame(drows)
dd['p_holm'] = np.nan
for variant in VARIANTS:
    m = (dd.variant == variant) & (dd.model == 'LR')
    dd.loc[m, 'p_holm'] = holm(dd.loc[m, 'p_boot'].values)
dd['significant_holm'] = dd.p_holm < 0.05
dd['inferential_status'] = np.where(dd.model == 'LR',
                                    'Holm within variant (8 comparisons)', 'exploratory: CI only')
dd.to_csv('results_deep_trainonly_diff.csv', index=False)

# ----------------------------------------------------------------------
# Contraste entre variantes (descriptif, LR C=1)
# ----------------------------------------------------------------------
crow = []
for enc in ENCODERS:
    for suffix in ('', '+clinical'):
        a = f'{enc}_trainonly{suffix}'
        for other in ('global', 'percarte'):
            b = f'{enc}_{other}{suffix}'
            for prot in ('cv', 'test'):
                yy = y if prot == 'cv' else y_te; k = 0 if prot == 'cv' else 1
                obs = fast_auc(yy, PRED[('LR', a)][k]) - fast_auc(yy, PRED[('LR', b)][k])
                lo, hi = ci(bci('LR', a, prot) - bci('LR', b, prot))
                crow.append({'encoder': enc, 'with_clinical': suffix == '+clinical',
                             'trainonly_minus': other, 'protocol': prot,
                             'diff_AUC': obs, 'lo': lo, 'hi': hi})
pd.DataFrame(crow).to_csv('results_deep_variant_contrast.csv', index=False)

# ----------------------------------------------------------------------
# Resume
# ----------------------------------------------------------------------
print('\nAUC (LR C=1), CV poolee / test, par variante :')
s = auc[auc.model == 'LR'][['encoder', 'variant', 'with_clinical', 'AUC_cv_pooled', 'AUC_cv_foldmean', 'AUC_test']]
print(s.round(3).to_string(index=False))
print('\nDifferences vs baseline clinique (LR C=1), variante trainonly, sonde LR C=1 :')
t = dd[(dd.variant == 'trainonly') & (dd.model == 'LR')][
    ['A', 'protocol', 'diff_AUC', 'lo', 'hi', 'p_boot', 'p_holm', 'significant_holm']]
print(t.round(4).to_string(index=False))
print('\nFamille LR C=1 par variante : comparaisons significatives apres Holm')
for variant in VARIANTS:
    m = (dd.variant == variant) & (dd.model == 'LR')
    print(f'   {variant:10} {int(dd.loc[m, "significant_holm"].sum())} / {int(m.sum())}')
print('\nContraste trainonly - autre variante (LR C=1) :')
print(pd.DataFrame(crow).round(4).to_string(index=False))
print('\nTermine : results_deep_trainonly.csv, results_deep_trainonly_diff.csv, '
      'results_deep_variant_contrast.csv')
