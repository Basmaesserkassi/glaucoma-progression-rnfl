#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
11_extract_deep_trainonly.py: frozen-encoder features WITHOUT using the test distribution
=================================================================================================
Context (response to the review). In 01_extract_features.py, the "global" normalisation of the
maps before the encoders uses two constants (mean and standard deviation of the pixels) computed
on ALL maps, including those of the test patients. No label is used, but it is a use of the test
distribution.

This script recomputes these two constants on the TRAINING patients only:

  - set 'train'  : constants computed on the patients of the official train set (file number
                   <= 300, i.e. 296 patients). Used for the train -> test protocol.
  - sets 'fold0'...'fold4': for each CV fold (5-fold StratifiedKFold, shuffle, seed 42,
                   exactly as in 03_revision.py), constants computed on the 4 training
                   folds only. Used for the CV.

For each set of constants, the 493 maps are passed through the two frozen encoders
(ResNet-50 and DINOv2 ViT-S/14, same settings as 01_extract_features.py), then saved.
The 'percarte' (per-map) normalisation only uses the map itself: it does not need to be redone.

An integrity check verifies that this code reproduces the existing 'global' features
(features_deep_<enc>_global.npy) on 32 maps when given the original constants.

Prerequisites: metadata.csv and features_deep_*_global.npy in the current folder; torch + timm.
Usage   : python 11_extract_deep_trainonly.py "path/to/RNFLT" > extract_trainonly_output.txt 2>&1
Outputs : folder deep_trainonly/ (<enc>_<set>.npy), deep_trainonly_constants.csv,
          deep_trainonly_folds.csv
Runtime : 12 extractions of 493 maps (6 sets x 2 encoders); a few minutes to
          a few tens of minutes depending on the processor.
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
# 1. Same loading / exclusion / cleaning as 01_extract_features.py
# ----------------------------------------------------------------------
meta = pd.read_csv('metadata.csv')
y = meta[TARGET].values.astype(int)
meta['num'] = meta.file.str.extract(r'(\d+)').astype(int)
is_test = (meta.num > SPLIT_AT).values
n = len(meta)

files = sorted(glob.glob(os.path.join(FOLDER, '*.npz')))[:N_LABELLED]
if not files:
    sys.exit(f'No .npz file in {FOLDER}')
names, maps = [], []
for i, f in enumerate(files):
    if i % 100 == 0:
        print(f'  loading {i}/{len(files)}...')
    d = np.load(f, allow_pickle=True)
    a = d['rnflt'].astype(np.float32)
    if (a <= 0).mean() * 100 <= MAX_INVALID_PCT:
        names.append(os.path.basename(f)); maps.append(a)
maps = np.stack(maps)
assert names == list(meta.file), (
    'The retained maps do not match the rows of metadata.csv '
    f'({len(names)} maps, {n} rows)')
clean = maps.copy()
for i in range(len(clean)):
    m = clean[i]
    bad = m <= 0
    if bad.any():
        m[bad] = np.median(m[~bad]) if (~bad).any() else 0.0
    clean[i] = m
print(f'\nMaps: {clean.shape}   match with metadata.csv: OK')

# ----------------------------------------------------------------------
# 2. Sets of constants (official train + 5 CV training folds)
# ----------------------------------------------------------------------
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
folds = list(skf.split(np.zeros((n, 1)), y))
SETS = {'train': np.where(~is_test)[0]}
for k, (tr, te) in enumerate(folds):
    SETS[f'fold{k}'] = tr
ALL = np.arange(n)                      # only for the integrity check

rows = []
for nm, idx in list(SETS.items()) + [('all (original, check)', ALL)]:
    v = clean[idx]
    rows.append({'set': nm, 'n_patients': len(idx), 'mu_um': float(v.mean()),
                 'sigma_um': float(v.std())})
cons = pd.DataFrame(rows)
cons.to_csv('deep_trainonly_constants.csv', index=False)
fold_id = np.zeros(n, dtype=int)
for k, (tr, te) in enumerate(folds):
    fold_id[te] = k
pd.DataFrame({'file': meta.file, 'fold': fold_id}).to_csv('deep_trainonly_folds.csv', index=False)
print('\nNormalisation constants (um):')
print(cons.round(3).to_string(index=False))
assert not (set(SETS['train']) & set(np.where(is_test)[0])), 'leakage: a test patient in the train set'
for k, (tr, te) in enumerate(folds):
    assert not (set(tr) & set(te))

# ----------------------------------------------------------------------
# 3. Frozen encoders
# ----------------------------------------------------------------------
try:
    import torch
    import torch.nn.functional as Fn
    import timm
except ImportError:
    sys.exit('\ntorch / timm not installed: pip install torch torchvision timm. '
             'The constants have been saved; rerun after installation.')

torch.set_num_threads(os.cpu_count() or 4)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'\nFrozen encoders — device = {dev}')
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
    # check: do we reproduce the original 'global' features?
    ref_path = f'features_deep_{enc}_global.npy'
    if os.path.exists(ref_path):
        ref = np.load(ref_path)
        test = extract(model, clean[:32], G_MU, G_SD)
        err = float(np.max(np.abs(test - ref[:32])))
        scale = float(np.max(np.abs(ref[:32])))
        status = 'OK' if err <= 1e-3 * max(scale, 1.0) else 'MISMATCH: check'
        print(f'   [{enc}] check vs {ref_path} (32 maps): max difference {err:.2e} '
              f'(scale {scale:.2f})  -> {status}')
    else:
        print(f'   [{enc}] {ref_path} not found: check skipped')
    for nm, idx in SETS.items():
        mu = float(clean[idx].mean()); sd = float(clean[idx].std())
        X = extract(model, clean, mu, sd)
        np.save(os.path.join(OUT, f'{enc}_{nm}.npy'), X)
        print(f'   -> {OUT}/{enc}_{nm}.npy  {X.shape}  (mu={mu:.2f}, sigma={sd:.2f}, '
              f'n_constants={len(idx)})')
print('\nDone. Now run: python 12_deep_trainonly_eval.py > deep_trainonly_output.txt 2>&1')
