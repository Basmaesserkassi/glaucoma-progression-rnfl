#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ETAPE 8 (v5) - Generateur des tableaux du manuscrit (JIIM, revision)
================================================================
Lit les CSV produits par 03_revision.py, 04 a 06, 09 a 14 et
metadata.csv ; ecrit TOUS les chiffres des tableaux sans aucune saisie manuelle.

Sorties :
  Tables_revision.docx          tableaux prets a coller dans le manuscrit
  Tables_revision.md            meme contenu en Markdown
  tables/*.csv                  un CSV par tableau
  analysis_manifest.json        parametres, versions, empreintes des fichiers sources

Usage (dossier contenant metadata.csv et results_*.csv) :
    python 08_make_tables.py > make_tables_output.txt 2>&1
Les fichiers absents sont signales et ignores (aucune valeur n'est inventee).
"""
import glob, hashlib, json, os, re, sys, time
import numpy as np
import pandas as pd

def have(f): return os.path.exists(f)
def need(f):
    if not have(f):
        sys.exit(f'ERREUR : fichier indispensable manquant : {f}')

# ----------------------------------------------------------------------
# 0. Controles d'integrite (arret en cas d'incoherence)
# ----------------------------------------------------------------------
need('metadata.csv'); need('results_revision.csv'); need('results_paired_diff.csv')
meta = pd.read_csv('metadata.csv')
y = meta['prog5'].values
num = meta.file.str.extract(r'(\d+)').astype(int)[0].values
train_ids = set(meta.file[num <= 300]); test_ids = set(meta.file[num > 300])
assert len(train_ids & test_ids) == 0, 'patients communs train/test'
assert len(train_ids | test_ids) == len(meta) == meta.file.nunique(), 'identifiants incoherents'
assert set(np.unique(y)).issubset({0, 1}), 'cible non binaire'
res = pd.read_csv('results_revision.csv')
pdiff = pd.read_csv('results_paired_diff.csv')
anchor = res[(res.model == 'LR') & (res.representation == 'md+age')].iloc[0]
assert abs(anchor.AUC_cv - 0.788) < 0.0015 and abs(anchor.AUC_test - 0.801) < 0.0015, \
    'ancrage md+age non reproduit (0.788 / 0.801)'
print(f'CONTROLES OK : {len(meta)} patients, {len(train_ids)} train / {len(test_ids)} test, '
      f'ancrage md+age = {anchor.AUC_cv:.3f} / {anchor.AUC_test:.3f}')

os.makedirs('tables', exist_ok=True)
TABLES = []          # (id, titre, DataFrame, note)

def add(tid, title, df, note=''):
    df = df.copy()
    df.to_csv(f'tables/{tid}.csv', index=False, encoding='utf-8-sig')
    TABLES.append((tid, title, df, note))
    print(f'   {tid:4} {title}  ({len(df)} lignes)')

def f3(v): return '' if pd.isna(v) else f'{v:.3f}'
def fs(v): return '' if pd.isna(v) else f'{v:+.3f}'
def auc_ci(a, lo, hi): return f'{a:.3f} [{lo:.3f}–{hi:.3f}]'
def _z(v): return 0.0 if abs(v) < 0.0005 else v      # evite l'affichage '-0.000'
def diff_ci(d, lo, hi): return f'{_z(d):+.3f} [{_z(lo):+.3f}, {_z(hi):+.3f}]'
def pfmt(p):
    if pd.isna(p): return ''
    return '<0.001' if p < 0.001 else f'{p:.3f}'

# ----------------------------------------------------------------------
# T1 : cohorte
# ----------------------------------------------------------------------
print('\nTableaux :')
def desc(d):
    rows = [('Patients, n', f'{len(d)}'),
            ('Age, years (mean ± SD)', f'{d.age.mean():.1f} ± {d.age.std():.1f}'),
            ('MD, dB (mean ± SD)', f'{d.md.mean():.2f} ± {d.md.std():.2f}'),
            ('Female, n (%)', f'{(d.gender.str.lower() == "female").sum()} ({(d.gender.str.lower() == "female").mean()*100:.1f}%)'),
            ('Glaucoma, n (%)', f'{int(d.glaucoma.sum())} ({d.glaucoma.mean()*100:.1f}%)')]
    for c in sorted([c for c in d.columns if re.fullmatch(r'prog\d', c)]):
        rows.append((f'{c}, positives, n (%)', f'{int(d[c].sum())} ({d[c].mean()*100:.1f}%)'))
    return rows
a, b, c = desc(meta), desc(meta[num <= 300]), desc(meta[num > 300])
add('T1', 'Characteristics of the analysed cohort',
    pd.DataFrame({'Variable': [r[0] for r in a], 'Cohort': [r[1] for r in a],
                  'Training': [r[1] for r in b], 'Official test': [r[1] for r in c]}),
    'prog5 = progression.td_pointwise_no_p_cut (main target). Counts for the six definitions refer to the whole cohort.')

# ----------------------------------------------------------------------
# T2 : performances
# ----------------------------------------------------------------------
REPS = ['age', 'md', 'md+age', 'md+age+tds', 'rnflt', 'rnflt+md+age', 'rnflt+clinical']
if 'rnflt+age' in res.representation.values:
    REPS.insert(5, 'rnflt+age')
MOD = [m for m in ['LR', 'GBM', 'RF', 'SVM'] if m in res.model.values]
rows = []
for r in REPS:
    row = {'Representation': r}
    for m in MOD:
        q = res[(res.model == m) & (res.representation == r)]
        if len(q):
            q = q.iloc[0]
            row[f'{m} CV'] = auc_ci(q.AUC_cv, q.AUC_cv_lo, q.AUC_cv_hi)
            row[f'{m} test'] = auc_ci(q.AUC_test, q.AUC_test_lo, q.AUC_test_hi)
    rows.append(row)
add('T2', 'AUC (95% bootstrap CI) by representation and model', pd.DataFrame(rows),
    'CV: pooled out-of-fold predictions, stratified 5-fold (seed 42). Test: official partition. '
    'CI: percentile bootstrap, 2000 resamples, identical resamples for all models.')

# ----------------------------------------------------------------------
# T3 : differences appariees
# ----------------------------------------------------------------------
pcol = 'p_boot'
def paired_table(df):
    out = pd.DataFrame({
        'Family': df.family, 'Model': df.model, 'Comparison': df.A + ' − ' + df.B,
        'Protocol': df.protocol.map({'cv': 'CV', 'test': 'test'}),
        'AUC difference [95% CI]': [diff_ci(d, l, h) for d, l, h in zip(df.diff_AUC, df.lo, df.hi)],
        'p (bootstrap)': df[pcol].map(pfmt), 'Holm-adjusted p': df.p_holm.map(pfmt)})
    return out
lr = pdiff[(pdiff.model == 'LR') & (~pdiff.family.str.startswith('deep'))]
primary = pdiff[pdiff.primary]
assert len(primary) == 1
pr = primary.iloc[0]
print(f'   comparaison principale : {pr.A} - {pr.B} (LR, CV) = {pr.diff_AUC:+.3f} [{pr.lo:+.3f}, {pr.hi:+.3f}]')
add('T3', 'Paired AUC differences, logistic regression', paired_table(lr),
    'Same patients, folds and bootstrap resamples for both models. Holm correction applied within each family. '
    'Primary comparison: rnflt+clinical − md+age+tds (LR, CV). The absence of a detectable difference '
    'does not demonstrate equivalence.')
oth = pdiff[(pdiff.model.isin(['GBM', 'RF', 'SVM'])) & (pdiff.family != 'clinical')]
add('S1', 'Paired AUC differences, non-linear models (GBM, RF, SVM-RBF)', paired_table(oth))

# ----------------------------------------------------------------------
# T4 : six definitions
# ----------------------------------------------------------------------
if have('results_six_labels.csv'):
    s6 = pd.read_csv('results_six_labels.csv')
    rows = []
    for _, r in s6.iterrows():
        rows.append({'Definition': r['name'], 'Positives / negatives': f'{int(r.n_pos)} / {int(r.n_neg)}',
                     'AUC md+age': auc_ci(r['AUC_md+age'], r['AUC_md+age_lo'], r['AUC_md+age_hi']),
                     'AUC md+age+tds': auc_ci(r['AUC_md+age+tds'], r['AUC_md+age+tds_lo'], r['AUC_md+age+tds_hi']),
                     'AUC rnflt+clinical': auc_ci(r['AUC_rnflt+clinical'], r['AUC_rnflt+clinical_lo'], r['AUC_rnflt+clinical_hi']),
                     'Difference [95% CI]': diff_ci(r['diff_rnflt+clin_minus_md+age+tds'], r.diff_lo, r.diff_hi),
                     'CI width / prog5': f'x{r.width_ratio_vs_prog5:.1f}'})
    add('T4', 'Six progression definitions (LR, cross-validation): exploratory analyses', pd.DataFrame(rows),
        'Differences = rnflt+clinical − md+age+tds. Counts for the whole cohort (n = %d). '
        'prog3 and prog4 (10 and 13 positives) are not interpretable.' % len(meta))
else:
    print('   [absent] results_six_labels.csv')

# ----------------------------------------------------------------------
# T5 : odds ratios (md+age)
# ----------------------------------------------------------------------
if have('results_oddsratios.csv'):
    orr = pd.read_csv('results_oddsratios.csv')
    q = orr[orr.model == 'md+age']
    sd = {'md': meta.md.std(), 'age': meta.age.std()}
    add('T5', 'Odds ratios per standard deviation, md+age model (L2 logistic regression, C = 1, balanced classes)',
        pd.DataFrame({'Variable': q.feature,
                      'SD in cohort': [f'{sd[f]:.2f} ' + ('dB' if f == 'md' else 'years') for f in q.feature],
                      'OR per +1 SD [95% CI]': [f'{o:.2f} [{l:.2f}–{h:.2f}]' for o, l, h in zip(q.OR_per_SD, q.OR_lo, q.OR_hi)]}),
        'Event: prog5 = 1. MD: more negative values = more damaged visual field. CI: percentile bootstrap, 1000 resamples. '
        'ORs of the 4- and 31-variable models are not reported (collinearity).')

# ----------------------------------------------------------------------
# S2 : encodeurs
# ----------------------------------------------------------------------
VARIANT_LABEL = {'trainonly': 'Train-only (main)', 'percarte': 'Per-map (sensitivity)', 'global': 'Global, all maps (secondary)'}
VARIANT_ORDER = ['trainonly', 'percarte', 'global']
ENC_LABEL = {'resnet50': 'ResNet-50', 'dinov2_vits14': 'DINOv2 ViT-S/14'}
ENC_ORDER = ['resnet50', 'dinov2_vits14']
MODEL_LABEL = {'LR': 'LR (C = 1)', 'LRcv': 'LRcv (exploratory)'}
def pretty_rep(a):
    for k, v in ENC_LABEL.items():
        if a.startswith(k):
            return v + (' + clinical' if a.endswith('+clinical') else ' alone')
    return a
def sort_variant(df):
    d = df.copy()
    d['_v'] = d.variant.map({k: i for i, k in enumerate(VARIANT_ORDER)})
    d['_e'] = d.encoder.map({k: i for i, k in enumerate(ENC_ORDER)})
    return d.sort_values(['_v', '_e'], kind='stable').drop(columns=['_v', '_e'])
if have('results_deep_trainonly.csv'):
    dt = pd.read_csv('results_deep_trainonly.csv')
    assert set(dt.variant) == set(VARIANT_ORDER), 'variantes inattendues dans results_deep_trainonly.csv'
    dt = sort_variant(dt)
    rows = []
    for _, q in dt.iterrows():
        rows.append({'Normalisation': VARIANT_LABEL[q.variant], 'Encoder': ENC_LABEL[q.encoder],
                     'Input': 'encoder + clinical variables' if q.with_clinical else 'encoder alone',
                     'Probe': MODEL_LABEL[q.model],
                     'CV AUC, pooled [95% CI]': auc_ci(q.AUC_cv_pooled, q.cv_lo, q.cv_hi),
                     'CV AUC, mean of folds': f3(q.AUC_cv_foldmean),
                     'Test AUC [95% CI]': auc_ci(q.AUC_test, q.test_lo, q.test_hi)})
    add('S2', 'Frozen general-purpose encoders: linear probe by input normalisation (LR, C = 1; LRcv, C chosen by inner cross-validation)',
        pd.DataFrame(rows),
        'ResNet-50 and DINOv2 ViT-S/14 (timm), 224 px, no fine-tuning. Train-only (main): mean and SD of the pixels of the training '
        'patients only (296 for the train-to-test evaluation; 394 or 395 per CV fold). Per-map: each map standardised by its own '
        'statistics. Global: constants computed on all 493 maps, including test patients and validation folds (no outcome information). '
        'The train-only variant was added in response to review. LRcv is exploratory: the pooled AUC is biased downwards when C varies '
        'across folds (see S3).')
else:
    print('   [absent] results_deep_trainonly.csv (executer 11_ et 12_)')
if have('results_tuned_probe_auc.csv'):
    t = pd.read_csv('results_tuned_probe_auc.csv')
    add('S3', 'Encoder probes: pooled AUC and mean of per-fold AUCs',
        pd.DataFrame({'Representation': t.representation, 'Model': t.model,
                      'Pooled CV AUC': t.AUC_cv_pooled.map(f3), 'CV AUC, mean of folds': t.AUC_cv_mean_of_folds.map(f3),
                      'Pooled − mean': t.pooled_minus_mean.map(fs), 'Test AUC': t.AUC_test.map(f3)}),
        'Features with global normalisation (06_tuned_probe.py). A fold-specific C (LRcv) changes the score scale between folds: the pooled AUC is then underestimated.')
if have('results_deep_trainonly_diff.csv'):
    dd_ = sort_variant(pd.read_csv('results_deep_trainonly_diff.csv'))
    def deep_diff_table(q, with_p):
        out = {'Normalisation': q.variant.map(VARIANT_LABEL), 'Encoder': q.encoder.map(ENC_LABEL),
               'Comparison': [pretty_rep(a) + ' − ' + b for a, b in zip(q.A, q.B)],
               'Protocol': q.protocol.map({'cv': 'CV', 'test': 'test'}),
               'AUC difference [95% CI]': [diff_ci(d, l, h) for d, l, h in zip(q.diff_AUC, q.lo, q.hi)]}
        if with_p:
            out['p (bootstrap)'] = q.p_boot.map(pfmt); out['Holm-adjusted p'] = q.p_holm.map(pfmt)
        return pd.DataFrame(out)
    q4 = dd_[dd_.model == 'LRcv']
    add('S4', 'Encoder probes with inner-CV regularisation (LRcv) versus the clinical LR baseline: paired differences (exploratory)',
        deep_diff_table(q4, False),
        'Exploratory: estimates and 95% CIs only, no p-values, because the pooled AUC of LRcv is biased when C varies across folds (S3). '
        'Encoder alone is compared with md+age and encoder + clinical variables with md+age+tds. A CI that includes zero is not evidence of equality.')
    q11 = dd_[dd_.model == 'LR']
    add('S11', 'Frozen encoders, pre-fixed probe (LR, C = 1) versus clinical baselines: paired differences by input normalisation',
        deep_diff_table(q11, True),
        'Family of 8 comparisons per normalisation (two encoders, with or without clinical variables, two protocols); Holm correction '
        'within each normalisation. Encoder alone is compared with md+age and encoder + clinical variables with md+age+tds.')
    print(f"   S11 : {int(q11.significant_holm.sum())} / {len(q11)} comparaisons significatives apres Holm "
          f"(train-only : {int(q11[q11.variant == 'trainonly'].significant_holm.sum())} / 8)")
else:
    print('   [absent] results_deep_trainonly_diff.csv (executer 12_)')
if have('results_deep_variant_contrast.csv'):
    vc = pd.read_csv('results_deep_variant_contrast.csv')
    vc['_e'] = vc.encoder.map({k: i for i, k in enumerate(ENC_ORDER)})
    vc = vc.sort_values(['_e', 'with_clinical', 'trainonly_minus', 'protocol'], ascending=[True, True, False, True], kind='stable')
    add('S15', 'Input normalisation of the frozen encoders: train-only minus the other two variants (LR, C = 1)',
        pd.DataFrame({'Encoder': vc.encoder.map(ENC_LABEL),
                      'Input': np.where(vc.with_clinical, 'encoder + clinical variables', 'encoder alone'),
                      'Comparison': 'train-only − ' + vc.trainonly_minus.map({'global': 'global', 'percarte': 'per-map'}),
                      'Protocol': vc.protocol.map({'cv': 'CV', 'test': 'test'}),
                      'AUC difference [95% CI]': [diff_ci(d, l, h) for d, l, h in zip(vc.diff_AUC, vc.lo, vc.hi)]}),
        'Descriptive paired differences (same patients, folds and bootstrap resamples); no equivalence test was made, '
        'so intervals that include zero do not show that the normalisations are equivalent.')
else:
    print('   [absent] results_deep_variant_contrast.csv')

# ----------------------------------------------------------------------
# S5 : complexite
# ----------------------------------------------------------------------
if have('results_timing.csv'):
    t = pd.read_csv('results_timing.csv')
    rows = []
    for _, r in t.iterrows():
        struct = (f'{int(r.n_coefficients)} coefficients' if pd.notna(r.n_coefficients) else
                  f'{int(r.n_trees)} trees, {int(r.n_nodes_total)} nodes' if pd.notna(r.n_trees) else
                  f'{int(r.n_support_vectors)} support vectors')
        rows.append({'Model': r.model, 'Representation': r.representation, 'Dimension': int(r.n_features),
                     'Structure': struct, 'Training (s)': f'{r.fit_median_s:.4f}',
                     'Inference, 1 patient (ms)': f'{r.predict_1patient_median_ms:.2f} (p95 {r.predict_1patient_p95_ms:.2f})'})
    add('S5', 'Complexity: model structure, training time (493 patients) and inference time', pd.DataFrame(rows),
        'CPU. Training: median. RF: single thread for inference.')
if have('results_timing_pipeline.csv'):
    t = pd.read_csv('results_timing_pipeline.csv')
    add('S6', 'Full pipeline time per patient (descriptor extraction + prediction)',
        pd.DataFrame({'Step': t.step, 'Median (ms)': t.median_ms.map(lambda v: f'{v:.2f}'),
                      'Mean (ms)': t.mean_ms.map(lambda v: f'{v:.2f}'), 'p95 (ms)': t.p95_ms.map(lambda v: f'{v:.2f}')}),
        'Excludes OCT acquisition and segmentation.')

# ----------------------------------------------------------------------
# S7 : ablation + sensibilite
# ----------------------------------------------------------------------
if have('results_group_ablation.csv'):
    t = pd.read_csv('results_group_ablation.csv')
    add('S7', 'Ablation by descriptor group (LR)',
        pd.DataFrame({'Configuration': t.setting, 'Dimension': t.dim, 'CV AUC': t.AUC_cv.map(f3), 'Test AUC': t.AUC_test.map(f3),
                      'Reference': t.reference,
                      'CV difference [95% CI]': [diff_ci(d, l, h) for d, l, h in zip(t.diff_cv, t.diff_cv_lo, t.diff_cv_hi)],
                      'Test difference [95% CI]': [diff_ci(d, l, h) for d, l, h in zip(t.diff_test, t.diff_test_lo, t.diff_test_hi)]}))
if have('results_sensitivity25.csv'):
    t = pd.read_csv('results_sensitivity25.csv')
    add('S8', 'Sensitivity: 25 descriptors (without the narrow 0–45° temporal sector)',
        pd.DataFrame({'Representation': t.representation, 'Dimension': t.dim, 'CV AUC': t.AUC_cv.map(f3), 'Test AUC': t.AUC_test.map(f3),
                      'Reference': t.reference,
                      'CV difference [95% CI]': [diff_ci(d, l, h) for d, l, h in zip(t.diff_cv, t.diff_cv_lo, t.diff_cv_hi)],
                      'Test difference [95% CI]': [diff_ci(d, l, h) for d, l, h in zip(t.diff_test, t.diff_test_lo, t.diff_test_hi)]}),
        'The code computes 27 descriptors: 5 global, 10 sectoral (S, N, I, T, T2; mean and SD) and 12 clock-hour. '
        'T (0–45°) and T2 (315–45°) overlap.')
if have('results_correlation.csv'):
    t = pd.read_csv('results_correlation.csv', index_col=0).round(2).reset_index().rename(columns={'index': 'Spearman'})
    add('S9', 'Spearman correlations between clinical variables', t,
        'The 31-variable model has rank 30: exact linear dependence between clock-hour and sectoral means; '
        'no VIF is reported for this model.')
if have('results_families.csv'):
    t = pd.read_csv('results_families.csv')
    EN = {
        'primary': ('1 comparison: LR, CV, rnflt+clinical \u2212 md+age+tds', 'Primary comparison (study design; not formally preregistered)'),
        'imaging': ('4 models \u00d7 7 pairs \u00d7 2 protocols', 'Secondary; Holm correction within the family'),
        'clinical': ('4 models \u00d7 2 pairs \u00d7 2 protocols', 'Secondary; Holm correction within the family'),
        'no_md': ('4 models \u00d7 2 pairs \u00d7 2 protocols; imaging without MD (rnflt+age)', 'Secondary; Holm correction within the family'),
        'deep': ('Frozen-encoder probes (LR, C = 1) versus clinical baselines', 'Secondary; Holm correction within the family'),
        'imaging_tuned': ('LRcv models', 'Exploratory; estimates and CIs only (pooled-AUC artefact, see S3)'),
        'clinical_tuned': ('LRcv models', 'Exploratory; estimates and CIs only (pooled-AUC artefact, see S3)'),
        'no_md_tuned': ('LRcv models; imaging without MD', 'Exploratory; estimates and CIs only'),
        'deep_tuned': ('LRcv encoders versus LRcv clinical baselines', 'Exploratory; estimates and CIs only'),
    }
    def _n(v): return '' if pd.isna(v) else str(int(v))
    add('S10', 'Comparison families and inferential status',
        pd.DataFrame({'Family': t.family, 'Comparisons, n': t.n_comparisons.map(_n),
                      'Definition': [EN.get(f, ('', ''))[0] for f in t.family],
                      'Status': [EN.get(f, ('', ''))[1] for f in t.family],
                      'CI excludes 0, n': t.n_CI_excludes_0.map(_n),
                      'Significant after Holm, n': t.n_significant_holm.map(_n),
                      'Smallest raw p': t.min_p_boot.map(pfmt)}),
        'Families defined in the analysis script; not formally preregistered. '
        'p-values: paired percentile bootstrap, 20,000 resamples (smallest attainable p = 0.0001); CIs: 2,000 resamples.')

# ----------------------------------------------------------------------
# Ecriture : Markdown + Word
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# S12 / S13 : robustesse (09_robustness.py)
# ----------------------------------------------------------------------
if have('results_repeated_cv_summary.csv'):
    t = pd.read_csv('results_repeated_cv_summary.csv')
    d = t[t.label != 'AUC']
    add('S12', 'Sensitivity to the cross-validation split: 20 repeated 5-fold CV (pooled out-of-fold AUC differences)',
        pd.DataFrame({'Model': d.model, 'Comparison': d.comparison.str.replace(' - ', ' − ', regex=False),
                      'Seed 42': d.seed42.map(fs), 'Mean of 20': d.mean_20.map(fs),
                      'SD': d.sd_20.map(f3), 'Min': d.min_20.map(fs), 'Max': d.max_20.map(fs),
                      'Repeats > 0, n/20': d.n_positive_of_20.map(lambda v: f'{int(v)}')}),
        'Same models and fixed hyperparameters as the main analysis; 20 additional random splits (seeds 1000–1019). '
        'The SD reflects split-to-split variability on the same 493 patients; it is not a confidence interval and does not '
        'capture sampling uncertainty (see the bootstrap CIs in T3 and S1).')
if have('results_precision.csv'):
    t = pd.read_csv('results_precision.csv')
    mcols = [c for c in t.columns if c.startswith('CI inside')]
    add('S13', 'Statistical precision of the main paired comparisons (LR)',
        pd.DataFrame({'Comparison': t.comparison.str.replace(' - ', ' − ', regex=False),
                      'Protocol': t.protocol,
                      'Difference [95% CI]': [diff_ci(e, l, h) for e, l, h in zip(t.estimate, t.ci_low, t.ci_high)],
                      'SE': t.SE.map(f3),
                      'Detectable difference (80% power, 2.8 SE)': t.min_detectable_diff_80pct_power.map(f3),
                      'CI within ±0.03': t[mcols[0]].map({True: 'yes', False: 'no'}),
                      'CI within ±0.05': t[mcols[1]].map({True: 'yes', False: 'no'}),
                      'CI within ±0.10': t[mcols[2]].map({True: 'yes', False: 'no'})}),
        'Margins of ±0.03, ±0.05 and ±0.10 were chosen after the analysis and only describe which differences '
        'the 95% CI excludes; they do not constitute a pre-specified equivalence test.')


# ----------------------------------------------------------------------
# S14 : methode d'agregation de la CV (10_aggregation_check.py)
# ----------------------------------------------------------------------
if have('results_aggregation_summary.csv') and have('results_aggregation_boot.csv'):
    t = pd.read_csv('results_aggregation_summary.csv')
    bt = pd.read_csv('results_aggregation_boot.csv')
    bci = {(r.model, r.comparison): diff_ci(r.foldmean_difference, r.ci_low, r.ci_high) for r in bt.itertuples()}
    is_diff = t.kind.str.startswith('difference')
    fmt = (lambda v: fs(v)) if False else None
    def cell_val(v, d): return fs(v) if d else f3(v)
    add('S14', 'Pooled out-of-fold AUC versus mean of per-fold AUCs (fixed-hyperparameter models)',
        pd.DataFrame({'Model': t.model,
                      'AUC or difference': t.item.str.replace(' - ', ' − ', regex=False),
                      'Pooled, seed 42': [cell_val(v, d) for v, d in zip(t.pooled_seed42, is_diff)],
                      'Mean of folds, seed 42': [cell_val(v, d) for v, d in zip(t.foldmean_seed42, is_diff)],
                      'Pooled, mean of 20 splits': [cell_val(v, d) for v, d in zip(t.pooled_mean20, is_diff)],
                      'Mean of folds, mean of 20 splits': [cell_val(v, d) for v, d in zip(t.foldmean_mean20, is_diff)],
                      'Mean-of-folds difference, seed 42 [95% CI]': [bci.get((m, i), '') if d else ''
                                                                    for m, i, d in zip(t.model, t.item, is_diff)]}),
        'The main analysis uses the pooled out-of-fold AUC. The mean of the five per-fold AUCs is shown as a sensitivity '
        'analysis; each fold holds about 99 patients and 29 events, so per-fold AUCs are noisy. CIs for the mean-of-folds '
        'difference resample patients within each fold (2,000 resamples). The 20 splits use seeds 1000–1019.')

# ----------------------------------------------------------------------
# S16 / S17 : metriques secondaires (13_threshold_metrics.py, 14_precision_at_k.py)
# ----------------------------------------------------------------------
MET_LABEL = {'AUROC': 'AUROC', 'AUPRC': 'AUPRC', 'MCC': 'MCC', 'bal_acc': 'Balanced accuracy'}
RULE_LABEL = {'score': '—', 'topk_prev': 'Prevalence rule', 'thr0.5': 'Probability ≥ 0.5'}
if have('results_threshold_metrics.csv') and have('results_threshold_metrics_diff.csv'):
    tm = pd.read_csv('results_threshold_metrics.csv')
    td = pd.read_csv('results_threshold_metrics_diff.csv')
    look = {(r.model, r.features, r.protocol, r.rule): r for r in tm.itertuples()}
    def value(model, feat, prot, rule, met):
        r = look[(model, feat, prot, 'topk_prev' if rule == 'score' else rule)]
        return {'AUROC': r.AUROC, 'AUPRC': r.AUPRC, 'MCC': r.mcc, 'bal_acc': r.bal_acc}[met]
    prim = td[td.comparison == 'rnflt+clinical - md+age+tds']
    r4d = td[(td.comparison == 'rnflt+age - md+age') & (td.model == 'LR')]
    sel = pd.concat([prim, r4d])
    excl = (sel.ci_lo > 0) | (sel.ci_hi < 0)
    rows = []
    for r, ex in zip(sel.itertuples(), excl):
        a, b = [x.strip() for x in r.comparison.split(' - ')]
        rows.append({'Comparison': a + ' − ' + b, 'Model': r.model, 'Protocol': 'CV' if r.protocol == 'cv' else 'test',
                     'Metric': MET_LABEL[r.metric], 'Threshold': RULE_LABEL[r.rule],
                     'Imaging': f3(value(r.model, a, r.protocol, r.rule, r.metric)),
                     'Clinical': f3(value(r.model, b, r.protocol, r.rule, r.metric)),
                     'Difference [95% CI]': diff_ci(r.diff, r.ci_lo, r.ci_hi),
                     'CI excludes 0': 'yes' if ex else 'no'})
    add('S16', 'Secondary metrics: AUPRC, MCC and balanced accuracy, paired differences (imaging minus clinical)', pd.DataFrame(rows),
        'AUPRC reference level = prevalence (0.292 in CV, 0.289 in the test partition). Prevalence rule: the k patients with the highest '
        'scores are flagged, k = training prevalence × number of evaluated patients (144 of 493 in CV, 58 of 197 in the test partition). '
        'The probability threshold of 0.5 is applied to logistic regression only. Predictions and flagged patients are fixed in the '
        'bootstrap (2,000 resamples, same resamples as the AUC differences). Descriptive: no p-values, no multiplicity correction. '
        'MCC and balanced accuracy under the same rule are not independent of each other.')
    p_ex = excl[(sel.comparison == 'rnflt+clinical - md+age+tds').values]
    n_ex = int(p_ex.sum()); n_cv = int(p_ex[(sel.protocol[sel.comparison == 'rnflt+clinical - md+age+tds'] == 'cv').values].sum())
    n_all = len(p_ex)
    only_thr = bool(prim[p_ex.values].rule.eq('topk_prev').all()) if n_ex else True
    print(f'   S16 : comparaison primaire, {n_ex} / {n_all} IC excluent 0 ({n_cv} en CV, {n_ex - n_cv} en test) ; '
          f'tous sous la regle prevalence : {only_thr}')
    if (n_all, n_ex, n_cv, only_thr) != (36, 8, 6, True):
        print('   ATTENTION : le texte du manuscrit annonce 8 IC sur 36 (6 en CV, 2 en test, tous sous la regle prevalence) ; '
              'mettre le texte a jour.')
else:
    print('   [absent] results_threshold_metrics*.csv (executer 13_)')
if have('results_precision_at_k.csv'):
    pk = pd.read_csv('results_precision_at_k.csv')
    add('S17', 'Precision among the k highest-scoring patients (LR): RNFL descriptors + clinical variables versus clinical variables only',
        pd.DataFrame({'Protocol': pk.protocol.map({'cv': 'CV', 'test': 'test'}),
                      '% flagged': (pk.frac_flagged * 100).map(lambda v: f'{v:.1f}'.rstrip('0').rstrip('.')),
                      'k': pk.k,
                      'Precision, imaging (true positives)': [f'{p:.3f} ({t})' for p, t in zip(pk.ppv_img, pk.tp_img)],
                      'Precision, clinical (true positives)': [f'{p:.3f} ({t})' for p, t in zip(pk.ppv_clin, pk.tp_clin)],
                      'Difference [95% CI]': [diff_ci(d, l, h) for d, l, h in zip(pk['diff'], pk.ci_lo, pk.ci_hi)]}),
        'Imaging = 27 RNFL descriptors + 4 clinical variables (rnflt+clinical); clinical = md+age+tds. The k highest-scoring patients are '
        're-selected in each bootstrap resample (2,000 resamples, same resamples as the AUC differences). Descriptive; no p-values, no '
        'multiplicity correction. Figure S1 shows the same values.')
    n_cv_ex = int(((pk.protocol == 'cv') & ((pk.ci_lo > 0) | (pk.ci_hi < 0))).sum())
    n_te_ex = int(((pk.protocol == 'test') & ((pk.ci_lo > 0) | (pk.ci_hi < 0))).sum())
    print(f'   S17 : IC excluant 0 : CV {n_cv_ex} / 8, test {n_te_ex} / 8')
    if (n_cv_ex, n_te_ex) != (1, 0):
        print('   ATTENTION : le texte annonce 1 IC sur 8 excluant 0 en CV et aucun en test ; mettre le texte a jour.')
else:
    print('   [absent] results_precision_at_k.csv (executer 14_)')

with open('Tables_revision.md', 'w', encoding='utf-8') as fh:
    for tid, title, df, note in TABLES:
        fh.write(f'### {tid}. {title}\n\n')
        fh.write('| ' + ' | '.join(df.columns) + ' |\n|' + '---|' * len(df.columns) + '\n')
        for _, r in df.iterrows():
            fh.write('| ' + ' | '.join('' if pd.isna(v) else str(v) for v in r.values) + ' |\n')
        if note: fh.write(f'\n*{note}*\n')
        fh.write('\n')

try:
    from docx import Document
    from docx.shared import Pt, Cm
    from docx.enum.section import WD_ORIENT
    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for side in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'):
        setattr(sec, side, Cm(1.5))
    doc.add_heading('Tables generated automatically from the result files (JIIM revision)', 1)
    doc.add_paragraph(f'Generated on {time.strftime("%Y-%m-%d %H:%M:%S")} by 08_make_tables.py. '
                      'No number is typed by hand.')
    for tid, title, df, note in TABLES:
        doc.add_heading(f'{tid}. {title}', 2)
        tb = doc.add_table(rows=1, cols=len(df.columns))
        tb.style = 'Light Grid Accent 1'
        for j, c in enumerate(df.columns):
            cell = tb.rows[0].cells[j]; cell.text = str(c)
            for p in cell.paragraphs:
                for run in p.runs: run.font.size = Pt(8); run.font.bold = True
        for _, r in df.iterrows():
            cells = tb.add_row().cells
            for j, v in enumerate(r.values):
                cells[j].text = '' if pd.isna(v) else str(v)
                for p in cells[j].paragraphs:
                    for run in p.runs: run.font.size = Pt(8)
        if note:
            p = doc.add_paragraph(note)
            for run in p.runs: run.font.size = Pt(8); run.font.italic = True
        if tid == 'S17' and have('precision_at_k.png'):
            doc.add_picture('precision_at_k.png', width=Cm(20))
            p = doc.add_paragraph('Figure S1. Precision among the k highest-scoring patients (LR), imaging + clinical versus clinical only; '
                                  'dotted line = prevalence. Same values as Table S17.')
            for run in p.runs: run.font.size = Pt(8); run.font.italic = True
    doc.save('Tables_revision.docx')
    print('\nTables_revision.docx ecrit')
except ImportError:
    print('\n[python-docx absent] Tables_revision.docx non genere (pip install python-docx) ; .md et .csv ecrits')

# ----------------------------------------------------------------------
# Manifeste d'analyse (tracabilite)
# ----------------------------------------------------------------------
def sha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()
ri = open('run_info.txt', encoding='utf-8').read() if have('run_info.txt') else ''
def grab(pat, default=None):
    m = re.search(pat, ri); return m.group(1) if m else default
nfeat = pd.read_csv('features_regional.csv', nrows=1).shape[1] if have('features_regional.csv') else None
EXPECTED = ['results_revision.csv', 'results_paired_diff.csv', 'results_six_labels.csv', 'results_oddsratios.csv',
            'results_timing.csv', 'results_timing_pipeline.csv', 'results_group_ablation.csv', 'results_sensitivity25.csv',
            'results_correlation.csv', 'results_vif.csv', 'results_families.csv', 'results_tuned_probe_auc.csv',
            'results_tuned_probe_diff.csv', 'results_lrcv_diagnostic.csv', 'results_lrcv_chosen_C.csv',
            'results_repeated_cv.csv', 'results_repeated_cv_summary.csv', 'results_precision.csv',
            'results_aggregation.csv', 'results_aggregation_summary.csv', 'results_aggregation_boot.csv',
            'results_deep_trainonly.csv', 'results_deep_trainonly_diff.csv', 'results_deep_variant_contrast.csv',
            'deep_trainonly_constants.csv', 'deep_trainonly_folds.csv', 'results_threshold_metrics.csv',
            'results_threshold_metrics_diff.csv', 'results_precision_at_k.csv', 'precision_at_k.png']
# scripts de l'analyse : 01-02 (extraction, plis), 03_revision v3.3, 04-09, 10-14, et CE generateur de tables.
# Les versions remplacees (03_revision.py = v3.2, anciens 08_make_tables*.py) sont exclues du manifeste.
_RUNNING = os.path.basename(__file__)
_all = (glob.glob('0[1-2]_*.py') + glob.glob('03_revision*.py') + glob.glob('0[4-9]_*.py') + glob.glob('1[0-4]_*.py'))
_superseded = sorted(f for f in _all if f == '03_revision.py' or (f.startswith('08_make_tables') and f != _RUNNING))
if _superseded:
    print('ATTENTION : versions remplacees presentes dans le dossier, exclues du manifeste :', ', '.join(_superseded),
          '\n   -> les deplacer dans un sous-dossier archive/ avant le depot.')
src = sorted(set(EXPECTED + ['metadata.csv', 'features_regional.csv', 'run_info.txt']
                 + [f for f in _all if f not in _superseded]))
manifest = {
    'dataset': 'Harvard-GDP', 'license_note': 'CC BY-NC-ND 4.0, recherche non commerciale uniquement',
    'n_patients': int(len(meta)), 'target': 'prog5 (progression.td_pointwise_no_p_cut)',
    'n_positive': int(y.sum()), 'official_train_size': len(train_ids), 'official_test_size': len(test_ids),
    'cv_folds': 5, 'random_seed': 42, 'feature_count': nfeat,
    'bootstrap_ci': int(grab(r'bootstrap IC = (\d+)') or grab(r'bootstrap = (\d+)') or 2000),
    'bootstrap_pvalues': int(grab(r'p-values = (\d+)') or 2000),
    'analysis_version': ('3.4 (3.3 + encodeurs train-only + metriques secondaires)'
                         if have('results_deep_trainonly.csv') and have('results_threshold_metrics.csv')
                         else ('3.3' if 'p_boot_B2000' in pdiff.columns else '3.2 (p-values sur 2000 tirages)')),
    'run_info_date': grab(r'date : (.+)'), 'python': grab(r'python : (\S+)'),
    'libraries': grab(r'(numpy [^\n]+)'), 'tables_generated': [t[0] for t in TABLES],
    'tables_generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    'source_files': {f: {'sha256': sha(f), 'modified': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(f)))}
                     for f in src if have(f)},
}
json.dump(manifest, open('analysis_manifest.json', 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print('analysis_manifest.json ecrit (version', manifest['analysis_version'] + ')')
print('\nFichiers : Tables_revision.docx, Tables_revision.md, tables/*.csv, analysis_manifest.json')
