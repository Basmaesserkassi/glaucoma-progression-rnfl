#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ETAPE 1/2 — Extraction des features Harvard-GDP
================================================
Charge les 500 patients labellises, masque les valeurs sentinelles,
exclut les cartes degradees, et extrait deux familles de features :

  A) REGIONALES  — statistiques par secteur RNFL (aucune dependance lourde)
  B) PROFONDES   — encodeur gele (ResNet-50 / DINOv2) si torch est installe

Usage :
    python 01_extract_features.py "path/to/RNFLT"

Sortie :
    features_regional.csv   toujours produit
    features_deep_<nom>.npy  si torch disponible
    metadata.csv             labels + attributs demographiques
"""
import sys, os, glob
import numpy as np
import pandas as pd

FOLDER = sys.argv[1] if len(sys.argv) > 1 else 'RNFLT'
N_LABELLED = 500          # labels de progression definis pour data_0001..0500
MAX_INVALID_PCT = 30.0    # seuil d'exclusion des cartes degradees
TARGET = 'prog5'          # label retenu (seul viable par sous-groupe)

# ----------------------------------------------------------------------
# 1. CHARGEMENT
# ----------------------------------------------------------------------
files = sorted(glob.glob(os.path.join(FOLDER, '*.npz')))[:N_LABELLED]
if not files:
    sys.exit(f'Aucun .npz dans {FOLDER}')
print(f'Fichiers labellises a traiter : {len(files)}\n')

maps, meta = [], []
for i, f in enumerate(files):
    if i % 100 == 0:
        print(f'  chargement {i}/{len(files)}...')
    d = np.load(f, allow_pickle=True)
    a = d['rnflt'].astype(np.float32)

    invalid = (a <= 0)
    pct_invalid = invalid.mean() * 100

    row = {
        'file': os.path.basename(f),
        'pct_invalid': pct_invalid,
        'md': float(d['md']),
        'age': float(d['age']),
        'gender': str(d['gender']),
        'race': str(d['race']),
        'hispanic': str(d['hispanic']),
        'glaucoma': int(d['glaucoma']),
    }
    for j, v in enumerate(d['progression']):
        row[f'prog{j}'] = int(v)
    # tds : 52 points de champ visuel (utile comme baseline clinique)
    if 'tds' in d.files:
        row['tds_mean'] = float(np.nanmean(d['tds']))
        row['tds_min'] = float(np.nanmin(d['tds']))

    meta.append(row)
    maps.append(a)

meta = pd.DataFrame(meta)
maps = np.stack(maps)
print(f'\nCartes chargees : {maps.shape}')

# ----------------------------------------------------------------------
# 2. EXCLUSION QUALITE
# ----------------------------------------------------------------------
keep = meta.pct_invalid <= MAX_INVALID_PCT
n_excl = int((~keep).sum())
print(f'\n[QUALITE] Seuil d\'exclusion : > {MAX_INVALID_PCT} % de pixels <= 0')
print(f'          Cartes exclues ....... {n_excl}')
print(f'          Cartes conservees .... {int(keep.sum())}')
if n_excl:
    print('          Fichiers exclus :',
          list(meta.loc[~keep, 'file'])[:10],
          '...' if n_excl > 10 else '')

meta = meta[keep].reset_index(drop=True)
maps = maps[keep.values]

print(f'\n[CIBLE] {TARGET} : {int(meta[TARGET].sum())} positifs / {len(meta)} '
      f'({meta[TARGET].mean()*100:.1f} %)')
print('\n[STRATES]')
for c in ('race', 'gender'):
    for k, v in meta[c].value_counts().items():
        pos = int(meta.loc[meta[c] == k, TARGET].sum())
        print(f'   {c:8} {str(k):26} n={v:>4}  positifs={pos:>4}')

# ----------------------------------------------------------------------
# 3. PRETRAITEMENT : masquage de la sentinelle
# ----------------------------------------------------------------------
# Les valeurs <= 0 sont des artefacts de segmentation, pas des mesures.
# On les remplace par la mediane des pixels VALIDES de la meme carte,
# ce qui evite de creer un gradient artificiel aux bords.
clean = maps.copy()
for i in range(len(clean)):
    m = clean[i]
    bad = m <= 0
    if bad.any():
        m[bad] = np.median(m[~bad]) if (~bad).any() else 0.0
    clean[i] = m
print(f'\n[PRETRAITEMENT] Sentinelles remplacees par la mediane intra-carte')
print(f'                Plage apres nettoyage : '
      f'{clean.min():.1f} - {clean.max():.1f} um')

# ----------------------------------------------------------------------
# 4A. FEATURES REGIONALES  (baseline clinique, sans dependance lourde)
# ----------------------------------------------------------------------
def regional_features(m):
    """Statistiques globales + 4 quadrants + 12 secteurs horaires."""
    H, W = m.shape
    cy, cx = H / 2.0, W / 2.0
    yy, xx = np.mgrid[0:H, 0:W]
    dy, dx = yy - cy, xx - cx
    r = np.sqrt(dy**2 + dx**2)
    theta = (np.degrees(np.arctan2(-dy, dx)) + 360) % 360

    f = [m.mean(), m.std(), np.percentile(m, 10), np.percentile(m, 50),
         np.percentile(m, 90)]

    # anneau peripapillaire : rayon 25 % a 60 % du demi-cote
    ring = (r > 0.25 * H / 2) & (r < 0.60 * H / 2)

    # 4 quadrants S / N / I / T
    for lo, hi in ((45, 135), (135, 225), (225, 315), (0, 45)):
        sel = ring & (theta >= lo) & (theta < hi)
        f += [m[sel].mean(), m[sel].std()] if sel.any() else [0.0, 0.0]
    sel = ring & ((theta >= 315) | (theta < 45))
    f += [m[sel].mean(), m[sel].std()] if sel.any() else [0.0, 0.0]

    # 12 secteurs horaires
    for k in range(12):
        sel = ring & (theta >= k * 30) & (theta < (k + 1) * 30)
        f.append(m[sel].mean() if sel.any() else 0.0)
    return np.array(f, dtype=np.float32)

print('\n[FEATURES A] Statistiques regionales...')
Xr = np.stack([regional_features(m) for m in clean])
cols = (['mean', 'std', 'p10', 'p50', 'p90']
        + [f'{q}_{s}' for q in ('S', 'N', 'I', 'T', 'T2') for s in ('mean', 'std')]
        + [f'clock_{k}' for k in range(12)])
pd.DataFrame(Xr, columns=cols).to_csv('features_regional.csv', index=False)
print(f'             -> features_regional.csv  {Xr.shape}')

meta.to_csv('metadata.csv', index=False)   # sauvegarde de securite

# ----------------------------------------------------------------------
# 4B. FEATURES PROFONDES  (encodeurs geles)
# ----------------------------------------------------------------------
try:
    import torch
    import torch.nn.functional as Fn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print('\n[FEATURES B] torch absent — extraction profonde ignoree.')
    print('             Pour l\'activer :  pip install torch torchvision timm')

if HAS_TORCH:
    torch.set_num_threads(os.cpu_count() or 4)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'\n[FEATURES B] Encodeurs geles — device = {dev}')

    # Deux normalisations, decidees A PRIORI :
    #   'global'   (PRINCIPALE) : (x - mu) / sigma avec mu, sigma calcules sur
    #              l'ensemble des cartes (aucun label utilise). Conserve le niveau
    #              d'epaisseur absolu, qui porte l'information clinique.
    #   'percarte' (SENSIBILITE) : standardisation carte par carte. Supprime le
    #              niveau d'epaisseur ; l'encodeur ne voit que la forme.
    G_MU, G_SD = float(clean.mean()), float(clean.std())
    print(f'   normalisation globale : mu = {G_MU:.2f} um, sigma = {G_SD:.2f} um')

    def to_tensor_batch(batch, mode):
        x = torch.from_numpy(batch).unsqueeze(1)              # N,1,H,W
        x = Fn.interpolate(x, size=(224, 224), mode='bilinear',
                           align_corners=False)
        if mode == 'global':
            x = (x - G_MU) / G_SD
        else:
            mu = x.mean(dim=(2, 3), keepdim=True)
            sd = x.std(dim=(2, 3), keepdim=True).clamp(min=1e-6)
            x = (x - mu) / sd
        return x.repeat(1, 3, 1, 1)

    MODELS = {}
    try:
        import timm
        MODELS['resnet50'] = timm.create_model('resnet50', pretrained=True,
                                               num_classes=0)
    except Exception as e:
        print(f'   resnet50 indisponible : {e}')
    try:
        import timm
        # img_size=224 : sans cela timm attend 518 px pour DINOv2 et plante
        MODELS['dinov2_vits14'] = timm.create_model(
            'vit_small_patch14_dinov2.lvd142m', pretrained=True, num_classes=0,
            img_size=224)
    except Exception as e:
        print(f'   dinov2 indisponible : {e}')

    for name, model in MODELS.items():
        try:
            model.eval().to(dev)
            with torch.no_grad():                     # test sur un lot factice
                model(torch.zeros(2, 3, 224, 224).to(dev))
            for mode in ('global', 'percarte'):
                feats, BS = [], 16
                with torch.no_grad():
                    for i in range(0, len(clean), BS):
                        if i % 160 == 0:
                            print(f'   {name} [{mode}] : {i}/{len(clean)}')
                        xb = to_tensor_batch(clean[i:i + BS], mode).to(dev)
                        feats.append(model(xb).cpu().numpy())
                X = np.concatenate(feats)
                np.save(f'features_deep_{name}_{mode}.npy', X)
                print(f'   -> features_deep_{name}_{mode}.npy  {X.shape}')
        except Exception as e:
            print(f'   !! {name} : extraction impossible ({type(e).__name__}: {e})')

# ----------------------------------------------------------------------
# 5. METADONNEES
# ----------------------------------------------------------------------
meta.to_csv('metadata.csv', index=False)
print(f'\n[SORTIE] metadata.csv  {meta.shape}')
print('\nEtape 1 terminee. Lance maintenant :  python 02_benchmark.py')
