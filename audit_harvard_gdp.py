#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Audit Harvard-GDP — disponibilite des attributs d'equite
========================================================
Usage :  python audit_harvard_gdp.py /chemin/vers/RNFLT

Produit : audit_gdp_summary.csv  (une ligne par patient)
          audit_gdp_figures.png  (4 panneaux)
          + rapport texte dans la console
"""
import sys, glob, os
import numpy as np
import pandas as pd

FOLDER = sys.argv[1] if len(sys.argv) > 1 else 'RNFLT'
OUT = 'audit_gdp'

files = sorted(glob.glob(os.path.join(FOLDER, '*.npz')))
if not files:
    sys.exit(f'Aucun .npz trouve dans {FOLDER}')
print(f'Fichiers detectes : {len(files)}\n')

# ---------- 1. Extraction ----------
rows, shapes, sentinels = [], [], []
for i, f in enumerate(files):
    if i % 200 == 0:
        print(f'  lecture {i}/{len(files)}...')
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
        # valeurs <=0 = artefacts / manquants
        r['pct_nonpos'] = float((a <= 0).mean() * 100)
        sentinels.append(float(np.nanmin(a)))

    if 'tds' in d.files:
        r['tds_mean'] = float(np.nanmean(d['tds']))

    rows.append(r)

df = pd.DataFrame(rows)
df.to_csv(f'{OUT}_summary.csv', index=False)

L = '=' * 68
print(f'\n{L}\nAUDIT HARVARD-GDP\n{L}')

# ---------- 2. Volume et integrite ----------
print(f'\n[1] VOLUME ET INTEGRITE')
print(f'    Patients ..................... {len(df)}')
print(f'    Dimensions RNFLT uniques ..... {set(shapes)}')
print(f'    Valeur minimale observee ..... {min(sentinels):.2f}')
print(f'    Sentinelle constante ? ....... '
      f'{"OUI" if len(set(np.round(sentinels,2)))==1 else "NON — varie"}')
print(f'    % pixels <= 0 (moyenne) ...... {df.pct_nonpos.mean():.2f} %')
print(f'    % pixels <= 0 (max) .......... {df.pct_nonpos.max():.2f} %')

# ---------- 3. Attributs d'equite ----------
print(f'\n[2] ATTRIBUTS D\'EQUITE  <<< LE POINT CLE')
for c in ('race', 'gender', 'hispanic'):
    if c not in df:
        continue
    vc = df[c].value_counts()
    print(f'\n    {c.upper()}')
    for k, v in vc.items():
        bar = '#' * int(v / max(1, len(df) / 45))
        print(f'      {str(k):14} {v:>5}  ({v/len(df)*100:5.1f} %)  {bar}')

print(f'\n    AGE : moyenne {df.age.mean():.1f} ans '
      f'(min {df.age.min():.0f}, max {df.age.max():.0f})')
print(f'    MD  : moyenne {df.md.mean():.2f} dB '
      f'(min {df.md.min():.2f}, max {df.md.max():.2f})')
if 'glaucoma' in df:
    g = int(df.glaucoma.sum())
    print(f'    GLAUCOME : {g}/{len(df)} ({g/len(df)*100:.1f} %)')

# ---------- 4. Les 6 definitions de progression ----------
print(f'\n[3] LES 6 DEFINITIONS DE PROGRESSION')
pcols = [c for c in df.columns if c.startswith('prog')]
for c in sorted(pcols):
    pos = int(df[c].sum())
    print(f'    {c} : {pos:>4} positifs / {len(df)}  ({pos/len(df)*100:5.2f} %)')

# ---------- 5. LE CROISEMENT DECISIF ----------
print(f'\n[4] PUISSANCE STATISTIQUE PAR SOUS-GROUPE  <<< DECIDE LA FAISABILITE')
print('    (nombre de cas POSITIFS par groupe — <20 = trop peu)\n')
for c in sorted(pcols):
    tab = df.groupby('race')[c].agg(['sum', 'count'])
    tab['taux_%'] = (tab['sum'] / tab['count'] * 100).round(1)
    tab.columns = ['positifs', 'n', 'taux_%']
    print(f'    --- {c} ---')
    for idx, row in tab.iterrows():
        flag = ''
        if row.positifs < 10:
            flag = '  <<< TROP PEU'
        elif row.positifs < 20:
            flag = '  <<< limite'
        print(f'      {str(idx):10} n={int(row.n):>4}  '
              f'positifs={int(row.positifs):>3}  '
              f'taux={row["taux_%"]:>5.1f} %{flag}')
    print()

# ---------- 6. Recommandation automatique ----------
print(f'[5] RECOMMANDATION')
best, best_min = None, -1
for c in sorted(pcols):
    m = df.groupby('race')[c].sum().min()
    if m > best_min:
        best_min, best = m, c
print(f'    Label le plus equilibre entre groupes : {best}')
print(f'    Cas positifs dans le plus petit groupe : {int(best_min)}')
if best_min >= 20:
    print('    -> Stratification par ascendance VIABLE')
elif best_min >= 10:
    print('    -> Stratification POSSIBLE mais IC larges — a rapporter explicitement')
else:
    print('    -> Stratification NON VIABLE sur ce label — regrouper ou changer de cible')

# ---------- 7. Figures ----------
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    df.race.value_counts().plot(kind='bar', ax=ax[0, 0], color='#4C72B0')
    ax[0, 0].set_title('Repartition par ascendance'); ax[0, 0].set_ylabel('patients')

    pr = pd.DataFrame({c: [df[c].mean() * 100] for c in sorted(pcols)}).T
    pr.plot(kind='barh', ax=ax[0, 1], legend=False, color='#DD8452')
    ax[0, 1].set_title('Taux de positifs par definition (%)')

    ct = df.groupby('race')[sorted(pcols)].sum()
    ct.plot(kind='bar', ax=ax[1, 0])
    ax[1, 0].set_title('Cas positifs par ascendance'); ax[1, 0].set_ylabel('n positifs')
    ax[1, 0].axhline(20, color='r', ls='--', lw=1, label='seuil n=20')
    ax[1, 0].legend(fontsize=7)

    ax[1, 1].hist(df.md.dropna(), bins=40, color='#55A868')
    ax[1, 1].set_title('Distribution de la deviation moyenne (MD)')
    ax[1, 1].set_xlabel('MD (dB)')

    plt.tight_layout()
    plt.savefig(f'{OUT}_figures.png', dpi=150)
    print(f'\n    Figures -> {OUT}_figures.png')
except ImportError:
    print('\n    matplotlib absent — figures non generees')

print(f'    Tableau  -> {OUT}_summary.csv')
print(L)
