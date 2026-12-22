#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STEP 2/2 — Benchmark and fairness audit  (version 2)
=====================================================
New compared with v1:
  * ablation of the clinical baselines: age only, MD only, MD+age, MD+age+TDS
  * "gain" column: AUC difference relative to the best clinical baseline
  * CI width reported explicitly (the key result of the fairness audit)
  * permutation test for the between-group gap

Usage:
    python 02_benchmark.py

Inputs : metadata.csv, features_regional.csv, features_deep_*.npy
Outputs: results_overall.csv, results_by_subgroup.csv, benchmark_figures.png

Note: some column names and representation keys written to the result files
are kept in their original French form ('positifs', 'strate', 'groupe',
'largeur_IC', 'ecart', 'age_seul', 'md_seul', 'clinique') so that the result
files keep the exact names used in the original analysis.
"""
import glob, os, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings('ignore')

TARGET = 'prog5'
N_SPLITS = 5
N_BOOT = 2000
SEED = 42
rng = np.random.default_rng(SEED)

meta = pd.read_csv('metadata.csv')
y = meta[TARGET].values
print(f'Patients: {len(meta)}   Positives: {y.sum()} ({y.mean()*100:.1f} %)')

# --- Official dataset split, reconstructed from the file number ---
# The progression_forecasting_use column is exposed in the Hugging Face
# viewer but absent from the distributed .npz files. Checked by SQL query:
#   training: data_0001-data_0300  (n=300)
#   test    : data_0301-data_0500  (n=200)
SPLIT_AT = 300
meta['num'] = meta.file.str.extract(r'(\d+)').astype(int)
is_test = (meta.num > SPLIT_AT).values
print(f'Official dataset split (300/200, reconstructed):')
print(f'   train  n={int((~is_test).sum()):>4}  positives={int(y[~is_test].sum()):>4}'
      f'  ({y[~is_test].mean()*100:.1f} %)')
print(f'   test   n={int(is_test.sum()):>4}  positives={int(y[is_test].sum()):>4}'
      f'  ({y[is_test].mean()*100:.1f} %)\n')

# ----------------------------------------------------------------------
# 1. REPRESENTATIONS COMPARED
# ----------------------------------------------------------------------
FEATS = {}

# -- Baseline 0: prevalence
FEATS['0_prevalence'] = np.zeros((len(meta), 1))

# -- CLINICAL ABLATION: from a single variable to the full block
#    Aim: find out how many variables are really sufficient.
FEATS['1_age_seul'] = meta[['age']].values
FEATS['2_md_seul'] = meta[['md']].values
FEATS['3_md+age'] = meta[['md', 'age']].values          # <<< THE KEY BASELINE
has_tds = 'tds_mean' in meta.columns
if has_tds:
    FEATS['4_md+age+tds'] = meta[['md', 'age', 'tds_mean', 'tds_min']].values

CLIN_BEST_KEY = '4_md+age+tds' if has_tds else '3_md+age'
CLIN = FEATS[CLIN_BEST_KEY]

# -- Regional imaging
if os.path.exists('features_regional.csv'):
    R = pd.read_csv('features_regional.csv').values
    FEATS['5_rnflt_regional'] = R
    FEATS['6_rnflt+md+age'] = np.hstack([R, FEATS['3_md+age']])
    if has_tds:
        FEATS['7_rnflt+clinique'] = np.hstack([R, CLIN])

# -- Frozen foundation encoders
for f in sorted(glob.glob('features_deep_*.npy')):
    name = os.path.basename(f).replace('features_deep_', '').replace('.npy', '')
    X = np.load(f)
    FEATS[f'8_deep_{name}'] = X
    FEATS[f'9_deep_{name}+clinique'] = np.hstack([X, CLIN])

print('Representations compared:')
for k, v in FEATS.items():
    print(f'   {k:34} {v.shape[1]:>5} dimensions')

# ----------------------------------------------------------------------
# 2. OUT-OF-FOLD PREDICTIONS
# ----------------------------------------------------------------------
# Predictions are pooled before computing the metrics: with n=45 for the
# Asian group, a metric computed fold by fold would rest on ~3 positive
# cases and would be meaningless.
def new_clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, C=1.0,
                                            class_weight='balanced'))

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
OOF, HOLD = {}, {}
print('\nProtocol A — stratified cross-validation (493 patients)...')
for name, X in FEATS.items():
    oof = np.zeros(len(y))
    if name == '0_prevalence':
        for tr, te in skf.split(X, y):
            oof[te] = y[tr].mean()
    else:
        for tr, te in skf.split(X, y):
            clf = new_clf(); clf.fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
    OOF[name] = oof
    print(f'   {name:34} done')

print('\nProtocol B — official dataset split (300 train / 200 test)...')
for name, X in FEATS.items():
    if name == '0_prevalence':
        HOLD[name] = np.full(int(is_test.sum()), y[~is_test].mean())
    else:
        clf = new_clf(); clf.fit(X[~is_test], y[~is_test])
        HOLD[name] = clf.predict_proba(X[is_test])[:, 1]
    print(f'   {name:34} done')

# ----------------------------------------------------------------------
# 3. METRICS + BOOTSTRAP CIs
# ----------------------------------------------------------------------
def boot_ci(yt, yp, fn, n=N_BOOT):
    if len(np.unique(yt)) < 2:
        return (np.nan, np.nan, np.nan)
    vals, idx = [], np.arange(len(yt))
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        if len(np.unique(yt[s])) < 2:
            continue
        vals.append(fn(yt[s], yp[s]))
    if not vals:
        return (np.nan, np.nan, np.nan)
    return (fn(yt, yp), np.percentile(vals, 2.5), np.percentile(vals, 97.5))

rows = []
for name, oof in OOF.items():
    if name == '0_prevalence':
        auc, lo, hi, ap = 0.5, np.nan, np.nan, y.mean()
    else:
        auc, lo, hi = boot_ci(y, oof, roc_auc_score)
        ap, _, _ = boot_ci(y, oof, average_precision_score, n=500)
    rows.append({'representation': name, 'AUC': auc, 'AUC_lo': lo,
                 'AUC_hi': hi, 'AUPRC': ap})

overall = pd.DataFrame(rows)

# gain relative to the best purely clinical baseline
clin_keys = [k for k in FEATS if k[0] in '01234']
clin_best = overall[overall.representation.isin(clin_keys)].AUC.max()
overall['gain_vs_clinique'] = overall.AUC - clin_best
overall = overall.sort_values('AUC', ascending=False)
overall.to_csv('results_overall.csv', index=False)

L = '=' * 84
print('\n' + L + '\nOVERALL RESULTS\n' + L)
print(f'{"Representation":34}{"AUC-ROC (IC 95%)":26}{"AUPRC":>8}{"gain":>10}')
print('-' * 84)
for _, r in overall.iterrows():
    a = (f'{r.AUC:.3f}' if np.isnan(r.AUC_lo)
         else f'{r.AUC:.3f} [{r.AUC_lo:.3f}-{r.AUC_hi:.3f}]')
    g = '' if r.representation in clin_keys else f'{r.gain_vs_clinique:+.3f}'
    print(f'{r.representation:34}{a:26}{r.AUPRC:>8.3f}{g:>10}')

# --- Comparison of the two protocols ---
yt_h = y[is_test]
print('\n' + L + '\nPROTOCOL A (5-fold CV) vs PROTOCOL B (official split)\n' + L)
print(f'{"Representation":34}{"AUC (CV, n=493)":>18}{"AUC (official test)":>20}{"gap":>9}')
print('-' * 84)
cmp_rows = []
for name in FEATS:
    a = 0.5 if name == '0_prevalence' else roc_auc_score(y, OOF[name])
    b = (0.5 if name == '0_prevalence' or len(np.unique(yt_h)) < 2
         else roc_auc_score(yt_h, HOLD[name]))
    cmp_rows.append({'representation': name, 'AUC_cv': a, 'AUC_holdout': b,
                     'ecart': b - a})
    print(f'{name:34}{a:>18.3f}{b:>20.3f}{b-a:>+9.3f}')
pd.DataFrame(cmp_rows).to_csv('results_two_protocols.csv', index=False)

print(f'\nPrevalence (AUPRC floor) .............. {y.mean():.3f}')
print(f'Best CLINICAL baseline (AUC) ......... {clin_best:.3f}')
img = overall[~overall.representation.isin(clin_keys)]
if len(img):
    best_img = img.AUC.max()
    print(f'Best IMAGING representation .......... {best_img:.3f}')
    print(f'NET GAIN OF IMAGING .................. {best_img - clin_best:+.3f} AUC')
    if best_img - clin_best < 0.02:
        print('  -> Imaging brings no material gain '
              'beyond the clinical variables.')

# ----------------------------------------------------------------------
# 4. FAIRNESS AUDIT
# ----------------------------------------------------------------------
best = overall.iloc[0].representation
if best == '0_prevalence':
    best = overall.iloc[1].representation
print('\n' + L + f'\nFAIRNESS AUDIT — representation: {best}\n' + L)

sub = []
for strat in ('race', 'gender'):
    for g in meta[strat].dropna().unique():
        m = (meta[strat] == g).values
        yt, yp = y[m], OOF[best][m]
        if len(np.unique(yt)) < 2 or m.sum() < 10:
            continue
        auc, lo, hi = boot_ci(yt, yp, roc_auc_score)
        sub.append({'strate': strat, 'groupe': g, 'n': int(m.sum()),
                    'positifs': int(yt.sum()), 'AUC': auc, 'AUC_lo': lo,
                    'AUC_hi': hi, 'largeur_IC': hi - lo})

sub = pd.DataFrame(sub).sort_values(['strate', 'n'], ascending=[True, False])
sub.to_csv('results_by_subgroup.csv', index=False)

print(f'\n{"Stratum":8}{"Group":28}{"n":>5}{"pos":>5}  '
      f'{"AUC-ROC (IC 95%)":26}{"CI width":>11}')
print('-' * 84)
for _, r in sub.iterrows():
    print(f'{r.strate:8}{str(r.groupe):28}{r.n:>5}{r.positifs:>5}  '
          f'{r.AUC:.3f} [{r.AUC_lo:.3f}-{r.AUC_hi:.3f}]      '
          f'{r.largeur_IC:>6.3f}')

race = sub[sub.strate == 'race'].copy()
if len(race) > 1:
    gap = race.AUC.max() - race.AUC.min()
    print(f'\nMAXIMUM GAP between ancestry groups: {gap:.3f} AUC')
    print(f'   best : {race.loc[race.AUC.idxmax(), "groupe"]}')
    print(f'   worst: {race.loc[race.AUC.idxmin(), "groupe"]}')

    # --- The key result: the disparity in UNCERTAINTY ---
    ref = race.iloc[0]                       # largest group
    print(f'\nUNCERTAINTY DISPARITY  <<< MAIN RESULT')
    for _, r in race.iterrows():
        ratio = r.largeur_IC / ref.largeur_IC
        print(f'   {str(r.groupe):28} IC={r.largeur_IC:.3f}  '
              f'i.e. {ratio:.1f}x that of {ref.groupe}')

    # --- Permutation test on the gap ---
    lab = meta['race'].values
    obs = gap
    perm = []
    for _ in range(2000):
        p = rng.permutation(lab)
        a = []
        for g in race.groupe:
            mm = (p == g)
            if len(np.unique(y[mm])) > 1:
                a.append(roc_auc_score(y[mm], OOF[best][mm]))
        if len(a) > 1:
            perm.append(max(a) - min(a))
    pval = float(np.mean(np.array(perm) >= obs)) if perm else np.nan
    print(f'\nPermutation test (2000 draws): p = {pval:.3f}')
    print('   -> Gap NOT significant: compatible with chance.'
          if pval > 0.05 else
          '   -> Gap significant at the 5 % level.')

# ----------------------------------------------------------------------
# 5. FIGURES
# ----------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))

    d = overall[overall.representation != '0_prevalence'].sort_values('AUC')
    col = ['#C44E52' if r in clin_keys else '#4C72B0' for r in d.representation]
    err = np.vstack([d.AUC - d.AUC_lo, d.AUC_hi - d.AUC]).clip(min=0)
    ax[0].barh(d.representation, d.AUC, xerr=err, color=col, capsize=3)
    ax[0].axvline(0.5, color='k', ls='--', lw=1)
    ax[0].axvline(clin_best, color='#C44E52', ls=':', lw=1.5,
                  label='best clinical baseline')
    ax[0].set_xlabel('AUC-ROC'); ax[0].set_xlim(0.4, 1.0)
    ax[0].set_title('Clinical (red) vs imaging (blue)')
    ax[0].legend(fontsize=8); ax[0].tick_params(labelsize=8)

    for n in (best, '3_md+age'):
        if n in OOF:
            fpr, tpr, _ = roc_curve(y, OOF[n])
            ax[1].plot(fpr, tpr, label=f'{n} (AUC={roc_auc_score(y, OOF[n]):.3f})')
    ax[1].plot([0, 1], [0, 1], 'k--', lw=1)
    ax[1].set_xlabel('1 - specificity'); ax[1].set_ylabel('sensitivity')
    ax[1].set_title('ROC curves'); ax[1].legend(fontsize=8)

    if len(race):
        e2 = np.vstack([race.AUC - race.AUC_lo, race.AUC_hi - race.AUC]).clip(min=0)
        ax[2].bar(range(len(race)), race.AUC, yerr=e2, capsize=6,
                  color=['#4C72B0', '#DD8452', '#55A868'][:len(race)])
        ax[2].set_xticks(range(len(race)))
        ax[2].set_xticklabels([f'{str(g)[:18]}\nn={n}, pos={p}\nCI={w:.2f}'
                               for g, n, p, w in zip(race.groupe, race.n,
                                                     race.positifs,
                                                     race.largeur_IC)],
                              fontsize=7)
        ax[2].axhline(0.5, color='k', ls='--', lw=1)
        ax[2].set_ylabel('AUC-ROC'); ax[2].set_ylim(0, 1.05)
        ax[2].set_title('Fairness by ancestry\n(note the CI width)')

    plt.tight_layout()
    plt.savefig('benchmark_figures.png', dpi=150)
    print('\nFigures -> benchmark_figures.png')
except ImportError:
    pass

print('Tables  -> results_overall.csv, results_by_subgroup.csv')
