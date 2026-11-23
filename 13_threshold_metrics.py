#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
13_threshold_metrics.py : AUPRC, MCC et metriques a seuil (reponse a une demande eventuelle
                          de relecteur, cf. checklist Kline et al. JIIM 2026)
=====================================================================================
Meme donnees, memes plis (StratifiedKFold 5, shuffle, graine 42), memes modeles a
hyperparametres fixes et memes tirages bootstrap que 03_revision.py (meme generateur,
meme ordre de generation : IDX_CV puis IDX_TE). Les predictions ne sont pas ré-ajustees
dans les re-echantillons (comme pour l'AUC).

Metriques
  - AUPRC = precision moyenne (average_precision_score). Reference "au hasard" = prevalence.
  - Metriques a seuil, SANS regler le seuil sur les donnees evaluees :
      (a) seuil 0.5 sur la probabilite (LR et SVM sont 'balanced' ; GBM et RF ne le sont pas :
          pour eux ce seuil n'a pas de sens, il n'est donc applique qu'a LR) ;
      (b) seuil "prevalence" : on signale les k patients au score le plus eleve, avec
          k = prevalence du jeu d'ENTRAINEMENT x taille du jeu evalue. Applicable a tous les
          modeles ; ne depend que de la prevalence d'entrainement, pas des labels evalues.
    -> sensibilite, specificite, precision (PPV), exactitude equilibree, F1, MCC.
  - Differences appariees (imagerie - clinique) : IC 95 % bootstrap percentile (B = 2000).
    Pas de p-value ni de correction de Holm : analyse secondaire, descriptive.

Usage (dossier qui contient metadata.csv et features_regional.csv) :
    python 13_threshold_metrics.py > threshold_metrics_output.txt 2>&1
Sorties : results_threshold_metrics.csv, results_threshold_metrics_diff.csv
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from scipy.stats import rankdata
warnings.filterwarnings('ignore')

TARGET, SEED, N_SPLITS, N_BOOT, SPLIT_AT = 'prog5', 42, 5, 2000, 300

meta = pd.read_csv('metadata.csv')
y = meta[TARGET].values.astype(int)
meta['num'] = meta.file.str.extract(r'(\d+)').astype(int)
is_test = (meta.num > SPLIT_AT).values
n = len(meta); n_te = int(is_test.sum()); y_te = y[is_test]
R = pd.read_csv('features_regional.csv').values
assert len(R) == n
AGE_MD = meta[['md', 'age']].values
AGE = meta[['age']].values
CLIN = meta[['md', 'age', 'tds_mean', 'tds_min']].values      # clinique complete (4 variables)
SETS = {'md+age': AGE_MD, 'md+age+tds': CLIN, 'age': AGE, 'rnflt+clinical': np.hstack([R, CLIN]),   # modele principal (31 variables)
        'rnflt+md+age': np.hstack([R, AGE_MD]), 'rnflt+age': np.hstack([R, AGE])}


def make_lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))
def make_gbm():
    return GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=2,
                                      subsample=0.8, random_state=SEED)
def make_rf():
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                                  class_weight='balanced_subsample', n_jobs=-1, random_state=SEED)
def make_svm():
    return make_pipeline(StandardScaler(), SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced'))
MODELS = {'LR': make_lr, 'GBM': make_gbm, 'RF': make_rf, 'SVM': make_svm}


def score(clf, X):
    last = clf.steps[-1][1] if hasattr(clf, 'steps') else clf
    return clf.decision_function(X) if isinstance(last, SVC) else clf.predict_proba(X)[:, 1]


def run(make, X):
    """Memes predictions out-of-fold poolees et memes predictions test que 03_revision.py."""
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(n)
    for tr, te in skf.split(X, y):
        c = make(); c.fit(X[tr], y[tr]); oof[te] = score(c, X[te])
    c = make(); c.fit(X[~is_test], y[~is_test])
    return oof, score(c, X[is_test])


def fast_auc(yt, s):
    r = rankdata(s); n1 = yt.sum(); n0 = len(yt) - n1
    return (r[yt == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def conf_metrics(yt, pred):
    tp = int(((pred == 1) & (yt == 1)).sum()); tn = int(((pred == 0) & (yt == 0)).sum())
    fp = int(((pred == 1) & (yt == 0)).sum()); fn = int(((pred == 0) & (yt == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {'sens': sens, 'spec': spec, 'ppv': ppv, 'bal_acc': (sens + spec) / 2,
            'f1': f1, 'mcc': mcc}


def topk_labels(s, k):
    """1 pour les k scores les plus eleves (departage par l'ordre des rangs)."""
    lab = np.zeros(len(s), int)
    lab[np.argsort(-rankdata(s, method='ordinal'))[:k]] = 1
    return lab


# tirages identiques a 03_revision.py (meme graine, meme ordre de generation)
rng = np.random.default_rng(SEED)
IDX_CV = rng.integers(0, n, size=(N_BOOT, n))
IDX_TE = rng.integers(0, n_te, size=(N_BOOT, n_te))

prev_train_cv = {}    # prevalence d'entrainement par protocole
prev_train_te = float(y[~is_test].mean())
prev_all = float(y.mean())     # CV : prevalence des plis d'entrainement ~ prevalence globale (stratifie)
K_CV = int(round(prev_all * n)); K_TE = int(round(prev_train_te * n_te))
print(f'Patients {n} (train {int((~is_test).sum())} / test {n_te}) ; positifs {y.sum()} ({prev_all*100:.1f} %) ; '
      f'test {y_te.sum()} ({y_te.mean()*100:.1f} %)')
print(f'Seuil "prevalence" : k = {K_CV} patients signales en CV, {K_TE} sur le test\n')


def boot_metric(yt, s, lab, IDX, fn):
    v = np.full(len(IDX), np.nan)
    for i, ix in enumerate(IDX):
        yb = yt[ix]
        if yb.min() == yb.max():
            continue
        v[i] = fn(yb, s[ix], lab[ix])
    return v


METRICS = {
    'AUROC': lambda yb, sb, lb: fast_auc(yb, sb),
    'AUPRC': lambda yb, sb, lb: average_precision_score(yb, sb),
    'MCC':   lambda yb, sb, lb: conf_metrics(yb, lb)['mcc'],
    'bal_acc': lambda yb, sb, lb: conf_metrics(yb, lb)['bal_acc'],
}

store = {}   # (model, set, protocol) -> dict(y, s, labs{rule: lab})
rows = []
for mname, make in MODELS.items():
    for sname, X in SETS.items():
        oof, hold = run(make, X)
        for prot, yt, s, K in (('cv', y, oof, K_CV), ('test', y_te, hold, K_TE)):
            labs = {'topk_prev': topk_labels(s, K)}
            if mname == 'LR':
                labs['thr0.5'] = (s >= 0.5).astype(int)
            store[(mname, sname, prot)] = {'y': yt, 's': s, 'labs': labs}
            auc = fast_auc(yt, s); ap = average_precision_score(yt, s)
            base = {'model': mname, 'features': sname, 'protocol': prot,
                    'prevalence': yt.mean(), 'AUROC': auc, 'AUPRC': ap}
            for rule, lab in labs.items():
                rows.append({**base, 'rule': rule, 'n_flagged': int(lab.sum()), **conf_metrics(yt, lab)})
res = pd.DataFrame(rows)
res.to_csv('results_threshold_metrics.csv', index=False)

# controle d'integrite : on retrouve les AUC ancrees de 03_revision.py
a_cv = fast_auc(y, store[('LR', 'md+age', 'cv')]['s']); a_te = fast_auc(y_te, store[('LR', 'md+age', 'test')]['s'])
ap_cv = fast_auc(y, store[('LR', 'rnflt+clinical', 'cv')]['s']) - fast_auc(y, store[('LR', 'md+age+tds', 'cv')]['s'])
print(f'CONTROLE md+age (LR) : AUC CV {a_cv:.3f} (attendu 0.788) / test {a_te:.3f} (attendu 0.801) -> '
      f'{"OK" if abs(a_cv-0.788) < 5e-4 and abs(a_te-0.801) < 5e-4 else "ECART : verifier"}')
print(f'CONTROLE primaire (LR rnflt+clinical - md+age+tds, CV) : {ap_cv:+.3f} (attendu +0.001) -> '
      f'{"OK" if abs(ap_cv-0.001) < 6e-4 else "ECART : verifier"}\n')

pd.set_option('display.width', 200)
show = res[res.model == 'LR'].round(3)
print('=== LR : AUROC, AUPRC et metriques a seuil ===')
print(show[['features', 'protocol', 'rule', 'prevalence', 'AUROC', 'AUPRC', 'n_flagged', 'sens', 'spec',
            'ppv', 'bal_acc', 'f1', 'mcc']].to_string(index=False))

# ---- differences appariees avec IC bootstrap ----
COMP = [('rnflt+clinical', 'md+age+tds', 'PRIMAIRE (03_revision.py) : 27 descripteurs + 4 var. cliniques vs 4 var. cliniques'),
        ('rnflt+clinical', 'md+age', 'secondaire : vs md+age'),
        ('rnflt+md+age', 'md+age', 'secondaire : 27 descripteurs + md+age vs md+age'),
        ('rnflt+age', 'md+age', 'R4-d : imagerie sans MD vs MD+age'),
        ('rnflt+age', 'age', 'R4-d : imagerie sans MD vs age seul')]
drows = []
for mname in MODELS:
    for a, b, why in COMP:
        if mname != 'LR' and a == 'rnflt+age':
            continue
        for prot, IDX in (('cv', IDX_CV), ('test', IDX_TE)):
            A, B = store[(mname, a, prot)], store[(mname, b, prot)]
            # AUROC / AUPRC : une seule fois (ne dependent pas du seuil)
            jobs = [('score', 'AUROC', 'topk_prev'), ('score', 'AUPRC', 'topk_prev')]
            jobs += [(rule, met, rule) for rule in A['labs'] for met in ('MCC', 'bal_acc')]
            for rule_name, met, lab_key in jobs:
                fn = METRICS[met]
                va = boot_metric(A['y'], A['s'], A['labs'][lab_key], IDX, fn)
                vb = boot_metric(B['y'], B['s'], B['labs'][lab_key], IDX, fn)
                d = va - vb
                d = d[~np.isnan(d)]
                obs = fn(A['y'], A['s'], A['labs'][lab_key]) - fn(B['y'], B['s'], B['labs'][lab_key])
                drows.append({'model': mname, 'comparison': f'{a} - {b}', 'why': why, 'protocol': prot,
                              'rule': rule_name, 'metric': met, 'diff': obs,
                              'ci_lo': np.percentile(d, 2.5), 'ci_hi': np.percentile(d, 97.5),
                              'B_valid': len(d)})
dd = pd.DataFrame(drows)
dd.to_csv('results_threshold_metrics_diff.csv', index=False)
print('\n=== Differences appariees (IC 95 % bootstrap, B = 2000, descriptif) ===')
print(dd.round(3)[['model', 'comparison', 'protocol', 'metric', 'rule', 'diff', 'ci_lo', 'ci_hi']].to_string(index=False))
n_ex = int((dd.ci_lo > 0).sum() + (dd.ci_hi < 0).sum())
print(f'\nDifferences dont l\'IC exclut 0 : {n_ex} / {len(dd)}')
print('\nTermine : results_threshold_metrics.csv, results_threshold_metrics_diff.csv')
