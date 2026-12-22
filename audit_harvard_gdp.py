#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Harvard-GDP audit — availability of the fairness attributes
===========================================================
Usage:  python audit_harvard_gdp.py /path/to/RNFLT

Output: audit_gdp_summary.csv  (one row per patient)
        audit_gdp_figures.png  (4 panels)
        + text report in the console
"""
import sys, glob, os
import numpy as np
import pandas as pd

FOLDER = sys.argv[1] if len(sys.argv) > 1 else 'RNFLT'
OUT = 'audit_gdp'

files = sorted(glob.glob(os.path.join(FOLDER, '*.npz')))
if not files:
    sys.exit(f'No .npz file found in {FOLDER}')
print(f'Files detected: {len(files)}\n')

# ---------- 1. Extraction ----------
rows, shapes, sentinels = [], [], []
for i, f in enumerate(files):
    if i % 200 == 0:
        print(f'  reading {i}/{len(files)}...')
    d = np.load(f, allow_pickle=True)
    r = {'file': os.path.basename(f)}

    for k in ('glaucoma', 'md', 'age', 'gender', 'race', 'hispanic'):
        r[k] = d[k].item() if k in d.files else np.nan

    if 'progression' in d.files:
        for j, v in enumerate(d['progression']):
            r[f'prog{j}'] = int(v)

    if 'rnflt' in d.files:
        a = d['rnflt']
        shapes.append(a.shape)
        r['rnflt_min'] = float(np.nanmin(a))
        r['rnflt_max'] = float(np.nanmax(a))
        r['rnflt_mean'] = float(np.nanmean(a))
        # values <= 0 = artefacts / missing
        r['pct_nonpos'] = float((a <= 0).mean() * 100)
        sentinels.append(float(np.nanmin(a)))

    if 'tds' in d.files:
        r['tds_mean'] = float(np.nanmean(d['tds']))

    rows.append(r)

df = pd.DataFrame(rows)
df.to_csv(f'{OUT}_summary.csv', index=False)

L = '=' * 68
print(f'\n{L}\nHARVARD-GDP AUDIT\n{L}')

# ---------- 2. Volume and integrity ----------
print(f'\n[1] VOLUME AND INTEGRITY')
print(f'    Patients ..................... {len(df)}')
print(f'    Unique RNFLT dimensions ...... {set(shapes)}')
print(f'    Minimum observed value ....... {min(sentinels):.2f}')
print(f'    Constant sentinel? ........... '
      f'{"YES" if len(set(np.round(sentinels,2)))==1 else "NO — varies"}')
print(f'    % pixels <= 0 (mean) .......... {df.pct_nonpos.mean():.2f} %')
print(f'    % pixels <= 0 (max) ............ {df.pct_nonpos.max():.2f} %')

# ---------- 3. Fairness attributes ----------
print(f'\n[2] FAIRNESS ATTRIBUTES  <<< KEY POINT')
for c in ('race', 'gender', 'hispanic'):
    if c not in df:
        continue
    vc = df[c].value_counts()
    print(f'\n    {c.upper()}')
    for k, v in vc.items():
        bar = '#' * int(v / max(1, len(df) / 45))
        print(f'      {str(k):14} {v:>5}  ({v/len(df)*100:5.1f} %)  {bar}')

print(f'\n    AGE: mean {df.age.mean():.1f} years '
      f'(min {df.age.min():.0f}, max {df.age.max():.0f})')
print(f'    MD : mean {df.md.mean():.2f} dB '
      f'(min {df.md.min():.2f}, max {df.md.max():.2f})')
if 'glaucoma' in df:
    g = int(df.glaucoma.sum())
    print(f'    GLAUCOMA: {g}/{len(df)} ({g/len(df)*100:.1f} %)')

# ---------- 4. The 6 progression definitions ----------
print(f'\n[3] THE 6 PROGRESSION DEFINITIONS')
pcols = [c for c in df.columns if c.startswith('prog')]
for c in sorted(pcols):
    pos = int(df[c].sum())
    print(f'    {c} : {pos:>4} positives / {len(df)}  ({pos/len(df)*100:5.2f} %)')

# ---------- 5. THE DECISIVE CROSS-TABULATION ----------
print(f'\n[4] STATISTICAL POWER PER SUBGROUP  <<< DECIDES FEASIBILITY')
print('    (number of POSITIVE cases per group — <20 = too few)\n')
for c in sorted(pcols):
    tab = df.groupby('race')[c].agg(['sum', 'count'])
    tab['rate_%'] = (tab['sum'] / tab['count'] * 100).round(1)
    tab.columns = ['positives', 'n', 'rate_%']
    print(f'    --- {c} ---')
    for idx, row in tab.iterrows():
        flag = ''
        if row.positives < 10:
            flag = '  <<< TROP PEU'
        elif row.positives < 20:
            flag = '  <<< limite'
        print(f'      {str(idx):10} n={int(row.n):>4}  '
              f'positives={int(row.positives):>3}  '
              f'rate={row["rate_%"]:>5.1f} %{flag}')
    print()

# ---------- 6. Automatic recommendation ----------
print(f'[5] RECOMMENDATION')
best, best_min = None, -1
for c in sorted(pcols):
    m = df.groupby('race')[c].sum().min()
    if m > best_min:
        best_min, best = m, c
print(f'    Most balanced label across groups: {best}')
print(f'    Positive cases in the smallest group: {int(best_min)}')
if best_min >= 20:
    print('    -> Stratification by race VIABLE')
elif best_min >= 10:
    print('    -> Stratification POSSIBLE but wide CIs — report explicitly')
else:
    print('    -> Stratification NOT VIABLE on this label — merge groups or change target')

# ---------- 7. Figures ----------
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    df.race.value_counts().plot(kind='bar', ax=ax[0, 0], color='#4C72B0')
    ax[0, 0].set_title('Distribution by race'); ax[0, 0].set_ylabel('patients')

    pr = pd.DataFrame({c: [df[c].mean() * 100] for c in sorted(pcols)}).T
    pr.plot(kind='barh', ax=ax[0, 1], legend=False, color='#DD8452')
    ax[0, 1].set_title('Positive rate by definition (%)')

    ct = df.groupby('race')[sorted(pcols)].sum()
    ct.plot(kind='bar', ax=ax[1, 0])
    ax[1, 0].set_title('Positive cases by race'); ax[1, 0].set_ylabel('n positives')
    ax[1, 0].axhline(20, color='r', ls='--', lw=1, label='threshold n=20')
    ax[1, 0].legend(fontsize=7)

    ax[1, 1].hist(df.md.dropna(), bins=40, color='#55A868')
    ax[1, 1].set_title('Distribution of mean deviation (MD)')
    ax[1, 1].set_xlabel('MD (dB)')

    plt.tight_layout()
    plt.savefig(f'{OUT}_figures.png', dpi=150)
    print(f'\n    Figures -> {OUT}_figures.png')
except ImportError:
    print('\n    matplotlib not installed — figures not generated')

print(f'    Table    -> {OUT}_summary.csv')
print(L)
