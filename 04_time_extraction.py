#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chronometrage de la chaine COMPLETE pour un patient (reviewer 1, point 4)
=========================================================================
Mesure, sur CPU, chaque etape entre le fichier .npz et la probabilite :

  1. chargement du fichier .npz
  2. pretraitement de la carte RNFLT (remplacement des sentinelles <= 0)
  3. extraction des 27 descripteurs regionaux (+ md, age, tds_mean, tds_min)
  4. prediction de la regression logistique (rnflt + clinique, 31 variables)
  TOTAL = 1 + 2 + 3 + 4

Protocole : un patient a la fois (batch = 1), un passage d'echauffement non
chronometre, puis 3 passes chronometrees sur les N premiers patients retenus.
Le cache disque est donc chaud (lecture "typique" apres premiere ouverture).

Verification : les descripteurs recalcules ici doivent etre identiques a ceux
de features_regional.csv (ecart maximal affiche).

Usage (depuis le dossier qui contient metadata.csv et features_regional.csv) :
    python 04_time_extraction.py .
(le "." designe le dossier contenant les data_XXXX.npz ; sinon donner son chemin)

Sortie : results_timing_pipeline.csv
"""
import sys, os, glob, time, platform
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

FOLDER = sys.argv[1] if len(sys.argv) > 1 else '.'
N_FILES = 100
N_PASSES = 3

meta = pd.read_csv('metadata.csv')
Rdf = pd.read_csv('features_regional.csv')
files = []
for fn in meta.file.tolist():
    p = os.path.join(FOLDER, fn)
    if os.path.exists(p):
        files.append((p, fn))
    if len(files) == N_FILES:
        break
if not files:
    sys.exit(f'Aucun fichier .npz de metadata.csv trouve dans {FOLDER}')
print(f'Fichiers chronometres : {len(files)}   passes : {N_PASSES}')

# ----------------------------------------------------------------------
# Memes fonctions que 01_extract_features.py
# ----------------------------------------------------------------------
def preprocess(a):
    a = a.astype(np.float32)
    bad = a <= 0
    if bad.any():
        a = a.copy()
        a[bad] = np.median(a[~bad]) if (~bad).any() else 0.0
    return a

def regional_features(m):
    H, W = m.shape
    cy, cx = H / 2.0, W / 2.0
    yy, xx = np.mgrid[0:H, 0:W]
    dy, dx = yy - cy, xx - cx
    r = np.sqrt(dy**2 + dx**2)
    theta = (np.degrees(np.arctan2(-dy, dx)) + 360) % 360
    f = [m.mean(), m.std(), np.percentile(m, 10), np.percentile(m, 50),
         np.percentile(m, 90)]
    ring = (r > 0.25 * H / 2) & (r < 0.60 * H / 2)
    for lo, hi in ((45, 135), (135, 225), (225, 315), (0, 45)):
        sel = ring & (theta >= lo) & (theta < hi)
        f += [m[sel].mean(), m[sel].std()] if sel.any() else [0.0, 0.0]
    sel = ring & ((theta >= 315) | (theta < 45))
    f += [m[sel].mean(), m[sel].std()] if sel.any() else [0.0, 0.0]
    for k in range(12):
        sel = ring & (theta >= k * 30) & (theta < (k + 1) * 30)
        f.append(m[sel].mean() if sel.any() else 0.0)
    return np.array(f, dtype=np.float32)

def load(path):
    d = np.load(path, allow_pickle=True)
    a = d['rnflt']
    md = float(d['md']); age = float(d['age'])
    tds = d['tds'] if 'tds' in d.files else None
    return a, md, age, tds

def clinical(md, age, tds):
    return [md, age, float(np.nanmean(tds)), float(np.nanmin(tds))]

# ----------------------------------------------------------------------
# Modele : LR rnflt + clinique, entraine sur les 493 patients
# ----------------------------------------------------------------------
Xfull = np.hstack([Rdf.values, meta[['md', 'age', 'tds_mean', 'tds_min']].values])
clf = make_pipeline(StandardScaler(),
                    LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))
clf.fit(Xfull, meta.prog5.values)

# ----------------------------------------------------------------------
# Verification d'equivalence avec features_regional.csv
# ----------------------------------------------------------------------
maxdiff = 0.0
for p, fn in files[:20]:
    a, md, age, tds = load(p)
    f = regional_features(preprocess(a))
    ref = Rdf.values[meta.index[meta.file == fn][0]]
    maxdiff = max(maxdiff, float(np.max(np.abs(f - ref))))
print(f'Ecart maximal descripteurs recalcules vs features_regional.csv : {maxdiff:.2e}')
if maxdiff > 1e-3:
    print('   !! Les descripteurs different de ceux du benchmark : verifier avant usage.')

# ----------------------------------------------------------------------
# Chronometrage
# ----------------------------------------------------------------------
def one_pass(record):
    for p, _ in files:
        t0 = time.perf_counter()
        a, md, age, tds = load(p)
        t1 = time.perf_counter()
        m = preprocess(a)
        t2 = time.perf_counter()
        f = regional_features(m)
        x = np.concatenate([f, clinical(md, age, tds)])[None, :]
        t3 = time.perf_counter()
        clf.predict_proba(x)
        t4 = time.perf_counter()
        if record is not None:
            record['1_load_npz'].append(t1 - t0)
            record['2_preprocess'].append(t2 - t1)
            record['3_features_27+clinical'].append(t3 - t2)
            record['4_LR_predict'].append(t4 - t3)
            record['TOTAL'].append(t4 - t0)

one_pass(None)                      # echauffement, non chronometre
rec = {k: [] for k in ('1_load_npz', '2_preprocess', '3_features_27+clinical',
                       '4_LR_predict', 'TOTAL')}
for _ in range(N_PASSES):
    one_pass(rec)

rows = []
print('\n' + '-' * 70)
print(f'{"Etape":28}{"mediane (ms)":>14}{"moyenne":>10}{"ecart-type":>12}{"p95":>9}')
print('-' * 70)
for k, v in rec.items():
    v = np.array(v) * 1e3
    rows.append({'step': k, 'median_ms': np.median(v), 'mean_ms': v.mean(),
                 'std_ms': v.std(), 'p95_ms': np.percentile(v, 95), 'n': len(v)})
    print(f'{k:28}{np.median(v):>14.3f}{v.mean():>10.3f}{v.std():>12.3f}'
          f'{np.percentile(v, 95):>9.3f}')
print('-' * 70)
pd.DataFrame(rows).to_csv('results_timing_pipeline.csv', index=False)
print(f'\nMateriel : {platform.processor()} | cpu_count = {os.cpu_count()} | '
      f'python {sys.version.split()[0]} | {platform.platform()}')
print('Note : le nom exact du processeur et la RAM sont a recuperer avec PowerShell.')
print('Fichier -> results_timing_pipeline.csv')
