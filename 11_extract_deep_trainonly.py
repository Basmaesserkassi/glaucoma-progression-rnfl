#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
11_extract_deep_trainonly.py : features des encodeurs gelés SANS utiliser la distribution du test
=================================================================================================
Contexte (réponse à la revue). Dans 01_extract_features.py, la normalisation « globale » des
cartes avant les encodeurs utilise deux constantes (moyenne et écart-type des pixels) calculées
sur TOUTES les cartes, y compris celles des patients de test. Aucun label n'est utilisé, mais
c'est une utilisation de la distribution du test.

Ce script recalcule ces deux constantes uniquement sur les patients d'ENTRAÎNEMENT :

  - jeu 'train'  : constantes calculées sur les patients du train officiel (numéro de fichier
                   <= 300, soit 296 patients). Sert au protocole train -> test.
  - jeux 'fold0'...'fold4' : pour chaque pli de la CV (StratifiedKFold 5 plis, shuffle, graine 42,
                   exactement comme 03_revision.py), constantes calculées sur les 4 plis
                   d'entraînement uniquement. Sert à la CV.

Pour chaque jeu de constantes, les 493 cartes sont passées dans les deux encodeurs gelés
(ResNet-50 et DINOv2 ViT-S/14, mêmes réglages que 01_extract_features.py), puis sauvegardées.
La normalisation 'percarte' n'utilise que la carte elle-même : elle n'a pas besoin d'être refaite.

Un contrôle d'intégrité vérifie que ce code reproduit les features 'global' existantes
(features_deep_<enc>_global.npy) sur 32 cartes quand on lui donne les constantes d'origine.

Pré-requis : metadata.csv et features_deep_*_global.npy dans le dossier courant ; torch + timm.
Usage      : python 11_extract_deep_trainonly.py "path/to/RNFLT" > extract_trainonly_output.txt 2>&1
Sorties    : dossier deep_trainonly/ (<enc>_<jeu>.npy), deep_trainonly_constants.csv,
             deep_trainonly_folds.csv
Durée      : 12 extractions de 493 cartes (6 jeux x 2 encodeurs) ; quelques minutes à
             quelques dizaines de minutes selon le processeur.
"""
import sys, os, glob
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

FOLDER = sys.argv[1] if len(sys.argv) > 1 else 'RNFLT'
N_LABELLED = 500
MAX_INVALID_PCT = 30.0
TARGET, SEED, N_SPLITS, SPLIT_AT = 'prog5', 42, 5, 300
OUT = 'deep_trainonly'

# ----------------------------------------------------------------------
# 1. Même chargement / exclusion / nettoyage que 01_extract_features.py
# ----------------------------------------------------------------------
meta = pd.read_csv('metadata.csv')
y = meta[TARGET].values.astype(int)
meta['num'] = meta.file.str.extract(r'(\d+)').astype(int)
is_test = (meta.num > SPLIT_AT).values
n = len(meta)

files = sorted(glob.glob(os.path.join(FOLDER, '*.npz')))[:N_LABELLED]
if not files:
    sys.exit(f'Aucun .npz dans {FOLDER}')
names, maps = [], []
for i, f in enumerate(files):
    if i % 100 == 0:
        print(f'  chargement {i}/{len(files)}...')
    d = np.load(f, allow_pickle=True)
    a = d['rnflt'].astype(np.float32)
    if (a <= 0).mean() * 100 <= MAX_INVALID_PCT:
        names.append(os.path.basename(f)); maps.append(a)
maps = np.stack(maps)
assert names == list(meta.file), (
    'Les cartes retenues ne correspondent pas aux lignes de metadata.csv '
    f'({len(names)} cartes, {n} lignes)')
clean = maps.copy()
for i in range(len(clean)):
    m = clean[i]
    bad = m <= 0
    if bad.any():
        m[bad] = np.median(m[~bad]) if (~bad).any() else 0.0
    clean[i] = m
print(f'\nCartes : {clean.shape}   correspondance avec metadata.csv : OK')

# ----------------------------------------------------------------------
# 2. Jeux de constantes (train officiel + 5 plis d'entraînement de la CV)
# ----------------------------------------------------------------------
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
folds = list(skf.split(np.zeros((n, 1)), y))
SETS = {'train': np.where(~is_test)[0]}
for k, (tr, te) in enumerate(folds):
    SETS[f'fold{k}'] = tr
ALL = np.arange(n)                      # uniquement pour le contrôle d'intégrité

rows = []
for nm, idx in list(SETS.items()) + [('all (origine, controle)', ALL)]:
    v = clean[idx]
    rows.append({'set': nm, 'n_patients': len(idx), 'mu_um': float(v.mean()),
                 'sigma_um': float(v.std())})
cons = pd.DataFrame(rows)
cons.to_csv('deep_trainonly_constants.csv', index=False)
fold_id = np.zeros(n, dtype=int)
for k, (tr, te) in enumerate(folds):
    fold_id[te] = k
pd.DataFrame({'file': meta.file, 'fold': fold_id}).to_csv('deep_trainonly_folds.csv', index=False)
print('\nConstantes de normalisation (um) :')
print(cons.round(3).to_string(index=False))
assert not (set(SETS['train']) & set(np.where(is_test)[0])), 'fuite : un patient de test dans le train'
for k, (tr, te) in enumerate(folds):
    assert not (set(tr) & set(te))

# ----------------------------------------------------------------------
# 3. Encodeurs gelés
# ----------------------------------------------------------------------
try:
    import torch
    import torch.nn.functional as Fn
    import timm
except ImportError:
    sys.exit('\ntorch / timm absents : pip install torch torchvision timm. '
             'Les constantes ont ete sauvegardees ; relancer apres installation.')

torch.set_num_threads(os.cpu_count() or 4)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'\nEncodeurs gelés — device = {dev}')
os.makedirs(OUT, exist_ok=True)


def to_tensor_batch(batch, mu, sd):
    x = torch.from_numpy(batch).unsqueeze(1)
    x = Fn.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
    x = (x - mu) / sd
    return x.repeat(1, 3, 1, 1)


def extract(model, arr, mu, sd, BS=16):
    out = []
    with torch.no_grad():
        for i in range(0, len(arr), BS):
            out.append(model(to_tensor_batch(arr[i:i + BS], mu, sd).to(dev)).cpu().numpy())
    return np.concatenate(out)


ENCODERS = {
    'resnet50': lambda: timm.create_model('resnet50', pretrained=True, num_classes=0),
    'dinov2_vits14': lambda: timm.create_model('vit_small_patch14_dinov2.lvd142m',
                                               pretrained=True, num_classes=0, img_size=224),
}
G_MU, G_SD = float(cons.iloc[-1].mu_um), float(cons.iloc[-1].sigma_um)
for enc, build in ENCODERS.items():
    model = build().eval().to(dev)
    # contrôle : reproduit-on les features 'global' d'origine ?
    ref_path = f'features_deep_{enc}_global.npy'
    if os.path.exists(ref_path):
        ref = np.load(ref_path)
        test = extract(model, clean[:32], G_MU, G_SD)
        err = float(np.max(np.abs(test - ref[:32])))
        scale = float(np.max(np.abs(ref[:32])))
        status = 'OK' if err <= 1e-3 * max(scale, 1.0) else 'ECART : verifier'
        print(f'   [{enc}] controle vs {ref_path} (32 cartes) : ecart max {err:.2e} '
              f'(echelle {scale:.2f})  -> {status}')
    else:
        print(f'   [{enc}] {ref_path} introuvable : controle ignore')
    for nm, idx in SETS.items():
        mu = float(clean[idx].mean()); sd = float(clean[idx].std())
        X = extract(model, clean, mu, sd)
        np.save(os.path.join(OUT, f'{enc}_{nm}.npy'), X)
        print(f'   -> {OUT}/{enc}_{nm}.npy  {X.shape}  (mu={mu:.2f}, sigma={sd:.2f}, '
              f'n_constantes={len(idx)})')
print('\nTermine. Lance maintenant : python 12_deep_trainonly_eval.py > deep_trainonly_output.txt 2>&1')
