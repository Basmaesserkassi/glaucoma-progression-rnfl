#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ETAPE 3 - Analyses de revision, VERSION 3.3 (JIIM, manuscrit JDIM-D-26-03349)
===========================================================================
Memes plis et meme partition que 02_benchmark.py (StratifiedKFold 5 plis,
graine 42 ; split officiel reconstruit : numero de fichier <= 300 = train,
> 300 = test). Les tirages bootstrap sont identiques a la version 2 : les
resultats deja obtenus sont reproduits a l'identique.

  0. Controle : reproduit md+age = 0.788 (CV) / 0.801 (test)
  A. IC bootstrap (2000) sur les AUC, CV et partition officielle
  B. Differences d'AUC APPARIEES + IC 95 % + p-value bootstrap + correction
     de Holm (famille = 48 comparaisons imagerie vs clinique)
  C. Modeles non lineaires (GBM, RF, SVM-RBF), hyperparametres FIXES
  D. Six definitions de progression (AUC, AUPRC, IC, difference appariee)
  E. Odds ratios par ecart-type (md+age ; md+age+tds ; rnflt+clinique)
  F. Complexite : structure du modele, temps d'entrainement et d'inference
     (echauffement + mediane + percentile 95)
  G. Ablation par GROUPES de variables (retrait / ajout d'un groupe)
  H. Correlations (Spearman) et VIF des variables cliniques
  I. Sensibilite : 25 descripteurs (sans le secteur temporal etroit 0-45)
  J. Fichier run_info.txt (versions, graines, hyperparametres)

Si des fichiers features_deep_*.npy existent, ils sont evalues aussi.

Usage (depuis le dossier qui contient metadata.csv) :
    python 03_revision.py > revision_output.txt 2>&1
"""
import glob, os, sys, time, platform, warnings
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
warnings.filterwarnings('ignore')

TARGET = 'prog5'
SEED = 42
N_SPLITS = 5
N_BOOT = 2000          # tirages pour les IC (inchanges : memes valeurs que les versions precedentes)
N_BOOT_P = 20000       # tirages SEPARES pour les p-values (resolution 1e-4 au lieu de 1e-3)
SPLIT_AT = 300

# ----------------------------------------------------------------------
# DONNEES
# ----------------------------------------------------------------------
meta = pd.read_csv('metadata.csv')
y = meta[TARGET].values.astype(int)
meta['num'] = meta.file.str.extract(r'(\d+)').astype(int)
is_test = (meta.num > SPLIT_AT).values
n = len(meta)
print(f'Patients : {n}   Positifs : {y.sum()} ({y.mean()*100:.1f} %)')
print(f'Train : {int((~is_test).sum())}   Test : {int(is_test.sum())}\n')

# --- controles d'integrite (fuite train/test, correspondance lignes) ---
assert meta.file.is_unique, 'fichiers dupliques dans metadata.csv'
_tr_ids = set(meta.file[~is_test]); _te_ids = set(meta.file[is_test])
assert not (_tr_ids & _te_ids), 'patients communs entre train et test'
print(f'CONTROLE integrite : {len(_tr_ids)} train, {len(_te_ids)} test, 0 fichier commun, '
      f'{meta.file.nunique()} fichiers uniques (1 scan par patient)  ->  OK')
has_tds = 'tds_mean' in meta.columns
RDF = pd.read_csv('features_regional.csv')
assert len(RDF) == n, 'features_regional.csv et metadata.csv n\'ont pas le meme nombre de lignes'
RCOLS = list(RDF.columns)
R = RDF.values
AGE_MD = meta[['md', 'age']].values
CLIN_COLS = ['md', 'age', 'tds_mean', 'tds_min'] if has_tds else ['md', 'age']
CLIN = meta[CLIN_COLS].values

SETS = {
    'age':             meta[['age']].values,
    'md':              meta[['md']].values,
    'md+age':          AGE_MD,
    'md+age+tds':      CLIN,
    'rnflt':           R,
    'rnflt+md+age':    np.hstack([R, AGE_MD]),
    'rnflt+clinical':  np.hstack([R, CLIN]),
    'rnflt+age':       np.hstack([R, meta[['age']].values]),   # imagerie SANS md (R4-d)
}
for f in sorted(glob.glob('features_deep_*.npy')):
    nm = os.path.basename(f).replace('features_deep_', '').replace('.npy', '')
    X = np.load(f)
    if len(X) != n:
        print(f'   [ignore] {f} : {len(X)} lignes, attendu {n}')
        continue
    SETS[f'deep_{nm}'] = X
    SETS[f'deep_{nm}+clinical'] = np.hstack([X, CLIN])
print('Representations :', ', '.join(f'{k}({v.shape[1]})' for k, v in SETS.items()))

# ----------------------------------------------------------------------
# MODELES (hyperparametres fixes a priori, aucune recherche)
# ----------------------------------------------------------------------
def make_lr():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, C=1.0,
                                            class_weight='balanced'))
def make_gbm():
    return GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                      max_depth=2, subsample=0.8,
                                      random_state=SEED)
def make_rf():
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                                  class_weight='balanced_subsample',
                                  n_jobs=-1, random_state=SEED)
def make_svm():
    return make_pipeline(StandardScaler(),
                         SVC(kernel='rbf', C=1.0, gamma='scale',
                             class_weight='balanced'))
def make_lrcv():
    """LR dont la penalisation C est choisie par CV interne (5 plis, AUC),
    a l'interieur de chaque pli d'entrainement : aucune fuite vers le pli de test."""
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return make_pipeline(StandardScaler(),
                         LogisticRegressionCV(Cs=[1e-4, 1e-3, 1e-2, 1e-1, 1.0],
                                              cv=inner, scoring='roc_auc',
                                              class_weight='balanced',
                                              max_iter=3000, n_jobs=-1))
MODELS = {'LR': make_lr, 'GBM': make_gbm, 'RF': make_rf, 'SVM': make_svm,
          'LRcv': make_lrcv}

def score(clf, X):
    """Score continu pour l'AUC (proba si disponible, sinon decision)."""
    last = clf.steps[-1][1] if hasattr(clf, 'steps') else clf
    if isinstance(last, SVC):
        return clf.decision_function(X)
    return clf.predict_proba(X)[:, 1]

def run(make, X, yy, test_mask):
    """Predictions out-of-fold poolees (CV) + predictions sur le test officiel."""
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(yy))
    for tr, te in skf.split(X, yy):
        c = make(); c.fit(X[tr], yy[tr]); oof[te] = score(c, X[te])
    c = make(); c.fit(X[~test_mask], yy[~test_mask])
    hold = score(c, X[test_mask])
    return oof, hold

# ----------------------------------------------------------------------
# AUC rapide + bootstrap apparie (memes tirages pour TOUS les modeles)
# ----------------------------------------------------------------------
def fast_auc(yt, s):
    r = rankdata(s)
    n1 = yt.sum(); n0 = len(yt) - n1
    return (r[yt == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

rng = np.random.default_rng(SEED)
IDX_CV = rng.integers(0, n, size=(N_BOOT, n))
n_te = int(is_test.sum())
IDX_TE = rng.integers(0, n_te, size=(N_BOOT, n_te))
y_te = y[is_test]
# tirages supplementaires, generes APRES les precedents : les IC (B = 2000) restent identiques
IDX_P_CV = rng.integers(0, n, size=(N_BOOT_P, n))
IDX_P_TE = rng.integers(0, n_te, size=(N_BOOT_P, n_te))

def boot_auc(yt, s, IDX):
    v = []
    for ix in IDX:
        yb = yt[ix]
        if yb.min() == yb.max():
            v.append(np.nan); continue
        v.append(fast_auc(yb, s[ix]))
    return np.array(v)

def ci(v):
    v = v[~np.isnan(v)]
    return np.percentile(v, 2.5), np.percentile(v, 97.5)

def boot_p(d):
    """p-value bootstrap bilaterale pour H0 : difference = 0."""
    d = d[~np.isnan(d)]
    b = len(d)
    lo = (np.sum(d <= 0) + 1) / (b + 1)
    hi = (np.sum(d >= 0) + 1) / (b + 1)
    return float(min(1.0, 2 * min(lo, hi)))

def holm(pvals):
    """Correction de Holm (controle du risque d'erreur familial)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj

# ----------------------------------------------------------------------
# 0 + A + C : tous les modeles x toutes les representations
# ----------------------------------------------------------------------
PRED, BOOT, BOOTP, rows = {}, {}, {}, []
print('\n[A/C] Entrainement et evaluation...')
for mname, make in MODELS.items():
    for rname, X in SETS.items():
        if rname.startswith('deep_') and mname not in ('LR', 'LRcv'):
            continue          # sonde lineaire seulement pour les encodeurs (n=493, d>=384)
        t0 = time.time()
        oof, hold = run(make, X, y, is_test)
        PRED[(mname, rname)] = (oof, hold)
        bcv = boot_auc(y, oof, IDX_CV)
        bte = boot_auc(y_te, hold, IDX_TE)
        BOOT[(mname, rname, 'cv')] = bcv
        BOOT[(mname, rname, 'test')] = bte
        BOOTP[(mname, rname, 'cv')] = boot_auc(y, oof, IDX_P_CV)
        BOOTP[(mname, rname, 'test')] = boot_auc(y_te, hold, IDX_P_TE)
        a_cv, a_te = fast_auc(y, oof), fast_auc(y_te, hold)
        lcv, hcv = ci(bcv); lte, hte = ci(bte)
        ap = average_precision_score(y, oof)
        rows.append({'model': mname, 'representation': rname, 'dim': X.shape[1],
                     'AUC_cv': a_cv, 'AUC_cv_lo': lcv, 'AUC_cv_hi': hcv,
                     'AUPRC_cv': ap,
                     'AUC_test': a_te, 'AUC_test_lo': lte, 'AUC_test_hi': hte})
        print(f'   {mname:4} {rname:24} CV {a_cv:.3f} [{lcv:.3f}-{hcv:.3f}]   '
              f'test {a_te:.3f} [{lte:.3f}-{hte:.3f}]   ({time.time()-t0:.1f}s)')

res = pd.DataFrame(rows)
res.to_csv('results_revision.csv', index=False)

chk = res[(res.model == 'LR') & (res.representation == 'md+age')].iloc[0]
ok = abs(chk.AUC_cv - 0.788) < 0.0015 and abs(chk.AUC_test - 0.801) < 0.0015
print('\n[0] CONTROLE : LR md+age  CV = %.3f (attendu 0.788)   test = %.3f '
      '(attendu 0.801)  ->  %s' % (chk.AUC_cv, chk.AUC_test,
      'OK' if ok else 'ECART : verifier metadata.csv / graine / split'))
if not ok:
    print('   !! Les valeurs ne reproduisent pas le manuscrit. Ne PAS '
          'utiliser les sorties avant d\'avoir trouve la cause.')

# ----------------------------------------------------------------------
# B : differences appariees + p bootstrap + Holm
# ----------------------------------------------------------------------
print('\n[B] Differences d\'AUC appariees (A - B), p bootstrap, Holm')
IMG_PAIRS = [('rnflt', 'md'), ('rnflt', 'md+age'), ('rnflt', 'md+age+tds'),
             ('rnflt+md+age', 'md+age'), ('rnflt+clinical', 'md+age+tds'),
             ('rnflt+clinical', 'md'), ('rnflt+clinical', 'md+age')]
CLIN_PAIRS = [('md+age+tds', 'md+age'), ('md+age', 'md')]
NOMD_PAIRS = [('rnflt+age', 'md+age'), ('rnflt+age', 'age')]   # imagerie sans perimetrie (R4-d)
pairs = [(a, b, 'imaging') for a, b in IMG_PAIRS] + \
        [(a, b, 'clinical') for a, b in CLIN_PAIRS] + \
        [(a, b, 'no_md') for a, b in NOMD_PAIRS]
for k in SETS:
    if k.startswith('deep_') and not k.endswith('+clinical'):
        pairs.append((k, 'md+age', 'deep'))
    if k.startswith('deep_') and k.endswith('+clinical'):
        pairs.append((k, 'md+age+tds', 'deep'))

def paired(mname, a, b, prot):
    ya = y if prot == 'cv' else y_te
    key = 0 if prot == 'cv' else 1
    sa = PRED[(mname, a)][key]; sb = PRED[(mname, b)][key]
    d = BOOT[(mname, a, prot)] - BOOT[(mname, b, prot)]
    lo, hi = ci(d)
    dp = BOOTP[(mname, a, prot)] - BOOTP[(mname, b, prot)]
    return fast_auc(ya, sa) - fast_auc(ya, sb), lo, hi, boot_p(dp), boot_p(d)

drows = []
for mname in MODELS:
    for a, b, fam in pairs:
        if (mname, a) not in PRED or (mname, b) not in PRED:
            continue
        for prot in ('cv', 'test'):
            obs, lo, hi, p, p2000 = paired(mname, a, b, prot)
            drows.append({'model': mname, 'A': a, 'B': b, 'protocol': prot,
                          'family': (fam + ('_tuned' if mname == 'LRcv' else '')),
                          'diff_AUC': obs, 'lo': lo, 'hi': hi,
                          'CI_excludes_0': bool(lo > 0 or hi < 0),
                          'p_boot': p, 'p_boot_B2000': p2000,
                          'primary': bool(mname == 'LR' and prot == 'cv' and
                                          a == 'rnflt+clinical' and b == 'md+age+tds')})
dd = pd.DataFrame(drows)
dd['p_holm'] = np.nan
for fam in dd.family.unique():
    m = dd.family == fam
    dd.loc[m, 'p_holm'] = holm(dd.loc[m, 'p_boot'].values)
dd['significant_holm'] = dd.p_holm < 0.05
dd.to_csv('results_paired_diff.csv', index=False)

prim = dd[dd.primary].iloc[0]
print(f'   COMPARAISON PRINCIPALE (LR, CV, rnflt+clinical - md+age+tds) : '
      f'{prim.diff_AUC:+.3f} [{prim.lo:+.3f}, {prim.hi:+.3f}]  p_boot = {prim.p_boot:.3f}')
img = dd[dd.family == 'imaging']
print(f'   Famille "imaging" : {len(img)} comparaisons '
      f'({img.model.nunique()} modeles x {len(IMG_PAIRS)} paires x 2 protocoles)')
print(f'   IC excluant 0 (nominal) : {int(img.CI_excludes_0.sum())}   '
      f'significatives apres Holm : {int(img.significant_holm.sum())}')
nom = img[img.p_boot < 0.05].sort_values('p_boot')
if len(nom):
    print('   Comparaisons nominalement significatives (p_boot < 0.05) :')
    for _, r in nom.iterrows():
        print(f'      {r.model:4} {r.A:16} - {r.B:12} [{r.protocol:4}] '
              f'{r.diff_AUC:+.3f} [{r.lo:+.3f},{r.hi:+.3f}]  '
              f'p={r.p_boot:.4f}  p_holm={r.p_holm:.3f}')
print('   LR, toutes les paires :')
for _, r in dd[(dd.model == 'LR') & (dd.family != 'deep')].iterrows():
    print(f'      {r.A:16} - {r.B:12} [{r.protocol:4}] {r.diff_AUC:+.3f} '
          f'[{r.lo:+.3f}, {r.hi:+.3f}]  p={r.p_boot:.3f}')

# --- imagerie SANS md (R4-d) ---
print('   Imagerie sans perimetrie (rnflt + age), LR :')
for _, r in dd[(dd.model == 'LR') & (dd.family == 'no_md')].iterrows():
    print(f'      {r.A:16} - {r.B:12} [{r.protocol:4}] {r.diff_AUC:+.3f} '
          f'[{r.lo:+.3f}, {r.hi:+.3f}]  p={r.p_boot:.4f}')

# --- table des familles de comparaisons (statut inferentiel) ---
fam_def = {
    'primary':        ('1 comparaison : LR, CV, rnflt+clinical - md+age+tds',
                       'Comparaison principale (conception de l\'etude ; non enregistree formellement)'),
    'imaging':        ('4 modeles x 7 paires x 2 protocoles', 'Secondaire : Holm dans la famille'),
    'clinical':       ('4 modeles x 2 paires x 2 protocoles', 'Secondaire : Holm dans la famille'),
    'no_md':          ('4 modeles x 2 paires x 2 protocoles', 'Secondaire (imagerie sans md) : Holm dans la famille'),
    'deep':           ('sondes LR C=1 : encodeurs vs baseline clinique', 'Secondaire : Holm dans la famille'),
    'imaging_tuned':  ('LRcv', 'EXPLORATOIRE : IC seulement (artefact de poolage, voir 05/06)'),
    'clinical_tuned': ('LRcv', 'EXPLORATOIRE : IC seulement (artefact de poolage, voir 05/06)'),
    'no_md_tuned':    ('LRcv', 'EXPLORATOIRE : IC seulement'),
    'deep_tuned':     ('LRcv encodeurs vs baseline LRcv', 'EXPLORATOIRE : IC seulement (voir 06 pour la baseline LR C=1)'),
}
frows = [{'family': 'primary', 'n_comparisons': 1, 'definition': fam_def['primary'][0],
          'status': fam_def['primary'][1]}]
for f_ in dd.family.unique():
    frows.append({'family': f_, 'n_comparisons': int((dd.family == f_).sum()),
                  'definition': fam_def.get(f_, ('', ''))[0], 'status': fam_def.get(f_, ('', ''))[1],
                  'n_CI_excludes_0': int(dd.loc[dd.family == f_, 'CI_excludes_0'].sum()),
                  'n_significant_holm': int(dd.loc[dd.family == f_, 'significant_holm'].sum()),
                  'min_p_boot': float(dd.loc[dd.family == f_, 'p_boot'].min())})
pd.DataFrame(frows).to_csv('results_families.csv', index=False)
print(f'\n   Plus petite p-value possible : {2/(N_BOOT_P+1):.5f} (B = {N_BOOT_P}) ; '
      f'seuil de Holm pour la famille imaging : {0.05/len(img):.5f}')
print('   Familles (results_families.csv) :')
for r in frows[1:]:
    print(f"      {r['family']:15} {r['n_comparisons']:3d} comparaisons   "
          f"IC excluant 0 : {r['n_CI_excludes_0']:2d}   significatives Holm : {r['n_significant_holm']:2d}   "
          f"p min = {r['min_p_boot']:.4f}   [{r['status']}]")

# ----------------------------------------------------------------------
# D : six definitions de progression
# ----------------------------------------------------------------------
print('\n[D] Six definitions de progression (LR, CV 5 plis stratifie sur chaque label)')
print('    Positifs comptes sur la COHORTE entiere (n = %d).' % n)
names = {0: 'progression.md', 1: 'progression.vfi', 2: 'progression.td_pointwise',
         3: 'progression.md_fast', 4: 'progression.md_fast_no_p_cut',
         5: 'progression.td_pointwise_no_p_cut'}
lab_rows = []
prog_cols = sorted([c for c in meta.columns if c.startswith('prog') and c[4:].isdigit()],
                   key=lambda s: int(s[4:]))
for pc in prog_cols:
    yl = meta[pc].values.astype(int)
    if yl.sum() < 10 or (len(yl) - yl.sum()) < 10:
        print(f'   {pc}: trop peu de positifs ({yl.sum()}), ignore')
        continue
    out = {'label': pc, 'name': names.get(int(pc[4:]), pc),
           'n_pos': int(yl.sum()), 'n_neg': int(len(yl) - yl.sum()),
           'prevalence': yl.mean()}
    sc = {}
    for rname in ('md+age', 'md+age+tds', 'rnflt', 'rnflt+clinical'):
        oof, _ = run(make_lr, SETS[rname], yl, is_test)
        sc[rname] = oof
        b = boot_auc(yl, oof, IDX_CV)
        lo, hi = ci(b)
        out[f'AUC_{rname}'] = fast_auc(yl, oof)
        out[f'AUC_{rname}_lo'] = lo; out[f'AUC_{rname}_hi'] = hi
        out[f'AUPRC_{rname}'] = average_precision_score(yl, oof)
    v = []
    for ix in IDX_CV:
        yb = yl[ix]
        if yb.min() == yb.max():
            continue
        v.append(fast_auc(yb, sc['rnflt+clinical'][ix])
                 - fast_auc(yb, sc['md+age+tds'][ix]))
    lo, hi = np.percentile(v, [2.5, 97.5])
    out['diff_rnflt+clin_minus_md+age+tds'] = (out['AUC_rnflt+clinical']
                                               - out['AUC_md+age+tds'])
    out['diff_lo'] = lo; out['diff_hi'] = hi
    out['diff_p_boot'] = boot_p(np.array(v))
    lab_rows.append(out)
lab = pd.DataFrame(lab_rows)
ref_w = (lab.loc[lab.label == 'prog5', 'diff_hi'] - lab.loc[lab.label == 'prog5', 'diff_lo']).values
lab['diff_CI_width'] = lab.diff_hi - lab.diff_lo
lab['width_ratio_vs_prog5'] = lab.diff_CI_width / ref_w[0] if len(ref_w) else np.nan
lab.to_csv('results_six_labels.csv', index=False)
for _, r in lab.iterrows():
    print(f'   {r.label} ({r["name"]:34}) pos={r.n_pos:3} neg={r.n_neg:3}  '
          f'md+age {r["AUC_md+age"]:.3f}  md+age+tds {r["AUC_md+age+tds"]:.3f}  '
          f'rnflt {r["AUC_rnflt"]:.3f}  rnflt+clin {r["AUC_rnflt+clinical"]:.3f}  '
          f'diff {r["diff_rnflt+clin_minus_md+age+tds"]:+.3f} '
          f'[{r.diff_lo:+.3f},{r.diff_hi:+.3f}]  largeur x{r.width_ratio_vs_prog5:.1f}')

# ----------------------------------------------------------------------
# E : coefficients standardises et odds ratios (LR, L2, C = 1)
# ----------------------------------------------------------------------
print('\n[E] Odds ratios par ecart-type (LR L2 C=1 class_weight=balanced, 1000 bootstrap)')
print('    Evenement predit : progression.td_pointwise_no_p_cut = 1.')
print('    md : valeurs plus NEGATIVES = champ visuel plus altere ; OR par +1 SD de md.')
fn = {'md+age': ['md', 'age'],
      'md+age+tds': CLIN_COLS,
      'rnflt+clinical': RCOLS + CLIN_COLS}
orows = []
rng2 = np.random.default_rng(SEED + 1)
for rname in ('md+age', 'md+age+tds', 'rnflt+clinical'):
    X = SETS[rname]
    base = make_lr().fit(X, y)
    coef = base[-1].coef_[0]
    B = []
    for _ in range(1000):
        ix = rng2.integers(0, n, n)
        if y[ix].min() == y[ix].max():
            continue
        B.append(make_lr().fit(X[ix], y[ix])[-1].coef_[0])
    B = np.array(B)
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    for j, f in enumerate(fn[rname]):
        orows.append({'model': rname, 'feature': f, 'std_coef': coef[j],
                      'OR_per_SD': np.exp(coef[j]),
                      'OR_lo': np.exp(lo[j]), 'OR_hi': np.exp(hi[j])})
oo = pd.DataFrame(orows)
oo.to_csv('results_oddsratios.csv', index=False)
print(oo[oo.model.isin(['md+age', 'md+age+tds'])].round(3).to_string(index=False))
print('    (rnflt+clinical : voir results_oddsratios.csv ; descriptif, instable)')

# ----------------------------------------------------------------------
# F : complexite et temps (CPU), echauffement + mediane + p95
# ----------------------------------------------------------------------
print('\n[F] Complexite et temps (CPU, entrainement sur les %d patients)' % n)
def timeit(fn_, reps, warm):
    for _ in range(warm):
        fn_()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn_(); t.append(time.perf_counter() - t0)
    t = np.array(t)
    return float(np.median(t)), float(np.percentile(t, 95)), float(t.std())
trows = []
for mname, make in MODELS.items():
    if mname == 'LRcv':
        continue
    for rname in ('md+age', 'rnflt+clinical'):
        X = SETS[rname]
        f_med, f_p95, _ = timeit(lambda: make().fit(X, y), 10, 1)
        c = make().fit(X, y)
        last = c.steps[-1][1] if hasattr(c, 'steps') else c
        if mname == 'RF':
            c.set_params(n_jobs=1)   # latence reelle, sans cout de demarrage des threads
        x1 = X[:1]
        p1_med, p1_p95, _ = timeit(lambda: score(c, x1), 300, 20)
        pa_med, pa_p95, _ = timeit(lambda: score(c, X), 30, 3)
        row = {'model': mname, 'representation': rname, 'n_features': X.shape[1],
               'n_coefficients': X.shape[1] + 1 if mname == 'LR' else np.nan,
               'n_trees': np.nan, 'n_nodes_total': np.nan, 'n_support_vectors': np.nan,
               'fit_median_s': f_med, 'fit_p95_s': f_p95,
               'predict_1patient_median_ms': p1_med * 1e3,
               'predict_1patient_p95_ms': p1_p95 * 1e3,
               'predict_all_median_ms': pa_med * 1e3}
        if mname == 'GBM':
            row['n_trees'] = len(last.estimators_)
            row['n_nodes_total'] = int(sum(t[0].tree_.node_count for t in last.estimators_))
        elif mname == 'RF':
            row['n_trees'] = len(last.estimators_)
            row['n_nodes_total'] = int(sum(t.tree_.node_count for t in last.estimators_))
        elif mname == 'SVM':
            row['n_support_vectors'] = int(last.support_vectors_.shape[0])
        trows.append(row)
        print(f'   {mname:4} {rname:16} d={X.shape[1]:>3}  fit={f_med:.4f}s (p95 {f_p95:.4f})  '
              f'1 patient={p1_med*1e3:.3f} ms (p95 {p1_p95*1e3:.3f})')
pd.DataFrame(trows).to_csv('results_timing.csv', index=False)

# ----------------------------------------------------------------------
# G : ablation par GROUPES de variables (LR)
# ----------------------------------------------------------------------
print('\n[G] Ablation par groupes de variables (LR)')
GROUPS = {
    'global':  [i for i, c in enumerate(RCOLS) if c in ('mean', 'std', 'p10', 'p50', 'p90')],
    'sectors': [i for i, c in enumerate(RCOLS) if c.split('_')[0] in ('S', 'N', 'I', 'T', 'T2')],
    'clock':   [i for i, c in enumerate(RCOLS) if c.startswith('clock_')],
}
cover = sorted(sum(GROUPS.values(), []))
if cover != list(range(len(RCOLS))):
    print('   !! Les groupes ne couvrent pas exactement les colonnes regionales : '
          f'{len(cover)} / {len(RCOLS)}')
print('   Tailles : ' + ', '.join(f'{k}={len(v)}' for k, v in GROUPS.items())
      + f', clinical={len(CLIN_COLS)}')
BLOCK = {g: R[:, idx] for g, idx in GROUPS.items()}
BLOCK['clinical'] = CLIN
FULL = np.hstack([BLOCK[g] for g in ('global', 'sectors', 'clock', 'clinical')])

def eval_lr(X):
    oof, hold = run(make_lr, X, y, is_test)
    return oof, hold, boot_auc(y, oof, IDX_CV), boot_auc(y_te, hold, IDX_TE)

full_oof, full_hold, full_bcv, full_bte = eval_lr(FULL)
ref_cl = (PRED[('LR', 'md+age+tds')], BOOT[('LR', 'md+age+tds', 'cv')],
          BOOT[('LR', 'md+age+tds', 'test')])
grows = []
def add_row(setting, X_oof, X_hold, bcv, bte, ref_name, ref_oof, ref_hold, rbcv, rbte, dim):
    dcv = bcv - rbcv; dte = bte - rbte
    l1, h1 = ci(dcv); l2, h2 = ci(dte)
    a_cv, a_te = fast_auc(y, X_oof), fast_auc(y_te, X_hold)
    grows.append({'setting': setting, 'dim': dim,
                  'AUC_cv': a_cv, 'AUC_cv_lo': ci(bcv)[0], 'AUC_cv_hi': ci(bcv)[1],
                  'AUC_test': a_te, 'AUC_test_lo': ci(bte)[0], 'AUC_test_hi': ci(bte)[1],
                  'reference': ref_name,
                  'diff_cv': a_cv - fast_auc(y, ref_oof), 'diff_cv_lo': l1, 'diff_cv_hi': h1,
                  'diff_test': a_te - fast_auc(y_te, ref_hold), 'diff_test_lo': l2,
                  'diff_test_hi': h2})
    print(f'   {setting:22} CV {a_cv:.3f}  test {a_te:.3f}   vs {ref_name}: '
          f'CV {grows[-1]["diff_cv"]:+.3f} [{l1:+.3f},{h1:+.3f}]  '
          f'test {grows[-1]["diff_test"]:+.3f} [{l2:+.3f},{h2:+.3f}]')

print('   -- retrait d\'un groupe a partir du modele complet (rnflt+clinical) --')
for g in ('global', 'sectors', 'clock', 'clinical'):
    keep = [k for k in ('global', 'sectors', 'clock', 'clinical') if k != g]
    X = np.hstack([BLOCK[k] for k in keep])
    o, h, bc, bt = eval_lr(X)
    add_row(f'drop_{g}', o, h, bc, bt, 'full(31)', full_oof, full_hold,
            full_bcv, full_bte, X.shape[1])
print('   -- ajout d\'un groupe a la baseline clinique (md+age+tds) --')
for g in ('global', 'sectors', 'clock'):
    X = np.hstack([BLOCK['clinical'], BLOCK[g]])
    o, h, bc, bt = eval_lr(X)
    add_row(f'clinical+{g}', o, h, bc, bt, 'md+age+tds', PRED[('LR', 'md+age+tds')][0],
            PRED[('LR', 'md+age+tds')][1], BOOT[('LR', 'md+age+tds', 'cv')],
            BOOT[('LR', 'md+age+tds', 'test')], X.shape[1])
pd.DataFrame(grows).to_csv('results_group_ablation.csv', index=False)

# ----------------------------------------------------------------------
# H : correlations (Spearman) et VIF
# ----------------------------------------------------------------------
print('\n[H] Correlations (Spearman) et facteurs d\'inflation de variance (VIF)')
cdf = meta[CLIN_COLS]
corr = cdf.corr(method='spearman')
corr.to_csv('results_correlation.csv')
print(corr.round(2).to_string())

def vif_table(Xmat, names):
    Z = (Xmat - Xmat.mean(0)) / Xmat.std(0)
    C = np.corrcoef(Z, rowvar=False)
    v = np.diag(np.linalg.pinv(C))
    return pd.DataFrame({'feature': names, 'VIF': v})
vrows = []
for label, cols_, M in (('md+age', ['md', 'age'], meta[['md', 'age']].values),
                        ('md+age+tds', CLIN_COLS, CLIN),
                        ('rnflt+clinical', RCOLS + CLIN_COLS, SETS['rnflt+clinical'])):
    t = vif_table(M, cols_); t.insert(0, 'model', label); vrows.append(t)
vt = pd.concat(vrows)
vt.to_csv('results_vif.csv', index=False)
print(vt[vt.model != 'rnflt+clinical'].round(2).to_string(index=False))
Z31 = SETS['rnflt+clinical']
rank31 = int(np.linalg.matrix_rank(np.corrcoef(Z31, rowvar=False), tol=1e-8))
n_hi = int((vt[vt.model == 'rnflt+clinical'].VIF > 10).sum())
print(f'   rnflt+clinical : {Z31.shape[1]} variables, rang de la matrice de correlation = '
      f'{rank31} ; {n_hi} variables avec VIF > 10')
if rank31 < Z31.shape[1]:
    print('   -> matrice singuliere : les descripteurs sont des combinaisons lineaires '
          'les uns des autres ; les VIF de ce modele ne sont pas interpretables '
          '(valeurs affichees dans results_vif.csv a titre indicatif).')
print('   Lecture : VIF eleve = coefficients individuels peu precis, '
      'pas un modele invalide.')

# ----------------------------------------------------------------------
# I : sensibilite - 25 descripteurs (sans le secteur temporal etroit T_mean/T_std)
# ----------------------------------------------------------------------
print('\n[I] Sensibilite : 25 descripteurs (retrait de T_mean, T_std = secteur 0-45 degres)')
drop_cols = [c for c in ('T_mean', 'T_std') if c in RCOLS]
keep_idx = [i for i, c in enumerate(RCOLS) if c not in drop_cols]
R25 = R[:, keep_idx]
srows = []
for nm, X, ref27, refcl in (('rnflt25', R25, 'rnflt', 'md+age+tds'),
                            ('rnflt25+clinical', np.hstack([R25, CLIN]),
                             'rnflt+clinical', 'md+age+tds')):
    o, h, bc, bt = eval_lr(X)
    a_cv, a_te = fast_auc(y, o), fast_auc(y_te, h)
    for ref in (ref27, refcl):
        dcv = bc - BOOT[('LR', ref, 'cv')]; dte = bt - BOOT[('LR', ref, 'test')]
        l1, h1 = ci(dcv); l2, h2 = ci(dte)
        srows.append({'representation': nm, 'dim': X.shape[1],
                      'AUC_cv': a_cv, 'AUC_cv_lo': ci(bc)[0], 'AUC_cv_hi': ci(bc)[1],
                      'AUC_test': a_te, 'AUC_test_lo': ci(bt)[0], 'AUC_test_hi': ci(bt)[1],
                      'reference': ref,
                      'diff_cv': a_cv - fast_auc(y, PRED[('LR', ref)][0]),
                      'diff_cv_lo': l1, 'diff_cv_hi': h1,
                      'diff_test': a_te - fast_auc(y_te, PRED[('LR', ref)][1]),
                      'diff_test_lo': l2, 'diff_test_hi': h2})
        print(f'   {nm:18} CV {a_cv:.3f} test {a_te:.3f}   vs {ref:14} '
              f'CV {srows[-1]["diff_cv"]:+.3f} [{l1:+.3f},{h1:+.3f}]  '
              f'test {srows[-1]["diff_test"]:+.3f} [{l2:+.3f},{h2:+.3f}]')
pd.DataFrame(srows).to_csv('results_sensitivity25.csv', index=False)

# ----------------------------------------------------------------------
# J : tracabilite (reproductibilite)
# ----------------------------------------------------------------------
with open('run_info.txt', 'w', encoding='utf-8') as fh:
    fh.write(f'date : {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
    fh.write(f'python : {sys.version.split()[0]}   platform : {platform.platform()}\n')
    fh.write(f'processor : {platform.processor()}   cpu_count : {os.cpu_count()}\n')
    fh.write(f'numpy {np.__version__}  pandas {pd.__version__}  '
             f'scipy {scipy.__version__}  scikit-learn {sklearn.__version__}\n')
    fh.write(f'seed = {SEED}, folds = {N_SPLITS}, bootstrap IC = {N_BOOT} (percentile, '
             f'memes tirages pour tous les modeles) ; p-values = {N_BOOT_P} tirages separes, '
             f'split officiel : num <= {SPLIT_AT}\n')
    fh.write('LR : StandardScaler + LogisticRegression(L2, C=1, class_weight=balanced, max_iter=3000)\n')
    fh.write('GBM : n_estimators=200, learning_rate=0.05, max_depth=2, subsample=0.8\n')
    fh.write('RF : n_estimators=500, min_samples_leaf=5, class_weight=balanced_subsample\n')
    fh.write('SVM : RBF, C=1, gamma=scale, class_weight=balanced\n')
    fh.write('LRcv : LR L2, C in {1e-4..1} choisi par CV interne 5 plis (AUC) dans chaque pli d\'entrainement\n')
    fh.write('Aucune recherche d\'hyperparametres.\n')

# ----------------------------------------------------------------------
# SYNTHESE
# ----------------------------------------------------------------------
L = '=' * 84
print('\n' + L + '\nSYNTHESE (AUC CV ; partition officielle entre parentheses)\n' + L)
piv = res.pivot(index='representation', columns='model', values='AUC_cv')
pt = res.pivot(index='representation', columns='model', values='AUC_test')
def cell(m, r_):
    a, b = piv.loc[r_, m], pt.loc[r_, m]
    return f'{m}: {a:.3f} ({b:.3f})' if not np.isnan(a) else f'{m}: -'
for r_ in piv.index:
    print(f'{r_:40}' + '   '.join(cell(m, r_) for m in piv.columns))
print('\nFichiers : results_revision, results_paired_diff, results_six_labels, '
      'results_oddsratios, results_timing, results_group_ablation, '
      'results_correlation, results_vif, results_sensitivity25, results_families (.csv), run_info.txt')
print('Rappel : on rapporte les resultats tels quels, quel que soit leur sens.')
