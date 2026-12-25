# Reconnaissance de maisons — segmentation de nuages de points 3D

[![CI](https://github.com/yanimohellebi26/reconnaissance_maison-nuage-de-points/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/reconnaissance_maison-nuage-de-points/actions/workflows/ci.yml)
[![Licence MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yanimohellebi26/reconnaissance_maison-nuage-de-points/blob/main/notebooks/demo_colab.ipynb)

> **In English.** Each point of a 3D house scan gets its class: wall, roof, door or window. PointNet and PointNet++ are trained on two sets of generated houses and compared with two simple references. On the harder set, PointNet++ reaches 0.822 ± 0.009 mIoU over three seeds, against 0.568 for PointNet and 0.495 for copying the closest training house. The houses are synthetic, so nothing here says how the model would do on a real scan. [Take eight test houses apart](https://maisons-3d.vercel.app/en/).

**Démo : <https://maisons-3d.vercel.app>** ([in English](https://maisons-3d.vercel.app/en/)). Huit maisons de test se démontent selon les réponses du
réseau, à côté de la vérité. Pour entraîner soi-même le modèle :
[notebook Colab](https://colab.research.google.com/github/yanimohellebi26/reconnaissance_maison-nuage-de-points/blob/main/notebooks/demo_colab.ipynb).

Segmentation sémantique **point par point** de maisons en 3D : à partir d'un nuage
de points brut (coordonnées x, y, z uniquement, sans couleur ni image), le modèle
indique pour chaque point s'il appartient à un **mur**, une **porte**, une
**fenêtre** ou au **toit**. Les maisons sont générées procéduralement avec Blender,
échantillonnées en nuages de points étiquetés, puis apprises par **PointNet** et
**PointNet++** (PyTorch).

Projet réalisé pendant un stage sur la reconnaissance de formes architecturales
par apprentissage profond.

<p align="center">
  <img src="docs/images/maison_complexe.gif" alt="Nuage de points d'une maison du jeu complexe tournant sur lui-même, coloré par classe : mur, toit, porte, fenêtre" width="360">
</p>

*Ce que le modèle doit apprendre : une maison du jeu `complexe`, 2 048 points
colorés selon leur classe réelle (données d'entrée, pas une prédiction).*

## Démo sans installation

[maisons-3d.vercel.app](https://maisons-3d.vercel.app) relit des prédictions calculées à l'avance
(`results/complexe-*-graine0/predictions.npz`) ; aucun modèle ne tourne dans la page. Les huit
maisons sont les deux premières de chaque type par ordre alphabétique, choisies sans regarder
les scores. `python scripts/export_demo.py` refait ses données, et un test vérifie qu'elles
correspondent à `results/`.

Le notebook [`notebooks/demo_colab.ipynb`](notebooks/demo_colab.ipynb) s'ouvre
dans Google Colab : il entraîne PointNet++ sur le GPU gratuit de Colab, évalue
le modèle sur les maisons de test et affiche la matrice de confusion, les
prédictions et une animation vérité / prédiction. *Exécution > Modifier le type
d'exécution > GPU*, puis *Tout exécuter*.

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yanimohellebi26/reconnaissance_maison-nuage-de-points/blob/main/notebooks/demo_colab.ipynb)

## Pipeline

```mermaid
flowchart LR
    A["Blender (bpy)<br/>maisons procédurales"] -->|.blend| B["Échantillonnage<br/>des surfaces"]
    B -->|"points + label<br/>par point"| C["data/*.npz<br/>(versionnés)"]
    C --> D["PointNet /<br/>PointNet++"]
    D --> E["Label de chaque point :<br/>mur, porte, fenêtre, toit"]
    E --> F["Précision, IoU par classe,<br/>matrice de confusion, figures"]
```

## Les deux jeux de données

![Une maison de chaque jeu, colorée par classe réelle](docs/images/apercu_jeux.png)

| | `simple` | `complexe` |
|---|---|---|
| Maisons | 100, plans rectangulaires, carrés, en L et en U | 185 maisons « italiennes » : villa, townhouse, farmhouse, palazzo |
| Classes | 3 : mur (50 % des points), porte (19 %), fenêtre (31 %) | 4 : mur (35 %), toit (10 %), porte (11 %), fenêtre (44 %) |
| Points par maison | ≈ 2 000 | 2 048 |
| Découpage | 70 / 15 / 15 maisons (entraînement / validation / test) | 129 / 27 / 29 |
| Génération | `simple/generation/` | `complexe/generemaison/`, `complexe/preparation_données/` |

Les deux jeux sont versionnés sous une forme compacte (`data/simple.npz`,
`data/complexe.npz`, 4,5 Mo au total) : **Blender n'est pas nécessaire** pour
entraîner ou évaluer.

## Modèles

- **PointNet** (Qi et al., 2017) : T-Net d'alignement, convolutions 1×1 partagées
  entre les points, vecteur global par max-pooling concaténé aux caractéristiques
  locales, puis classification de chaque point.
- **PointNet++** (Qi et al., 2017) : deux couches *Set Abstraction*
  (échantillonnage par point le plus éloigné, regroupement par boule, mini-PointNet)
  puis deux couches *Feature Propagation* (interpolation sur les 3 plus proches
  voisins). La première version dépendait de l'extension CUDA `pointnet2_ops` ;
  ces opérations sont maintenant réécrites en PyTorch pur
  ([`maison3d/models/pointnet2.py`](maison3d/models/pointnet2.py)) : le modèle
  tourne sur CPU comme sur GPU, sans compilation.

Les deux modèles reçoivent 2 048 points centrés et ramenés dans la boule unité.
À l'entraînement, chaque maison subit une rotation aléatoire autour de l'axe
vertical, une mise à l'échelle (± 10 %) et un léger bruit.

## Résultats

Tous les scores sont mesurés sur les maisons de **test**, jamais vues à
l'entraînement. Ce tableau est écrit par `scripts/results_table.py` à partir des
fichiers `results/*/metrics.json` ; un test vérifie qu'il leur correspond.

<!-- RESULTATS:DEBUT -->
| Jeu | Méthode | Graines | Précision | mIoU | IoU par classe |
|---|---|---|---|---|---|
| `simple` | Classe majoritaire (référence) | — | 50,7 % | 0,169 | mur 0,507<br>porte 0,000<br>fenêtre 0,000 |
| `simple` | Maison la plus proche (référence) | — | 61,5 % | 0,377 | mur 0,560<br>porte 0,287<br>fenêtre 0,282 |
| `simple` | PointNet | 3 | 61,6 ± 1,8 % | 0,413 ± 0,032 | mur 0,536 ± 0,016<br>porte 0,334 ± 0,073<br>fenêtre 0,369 ± 0,093 |
| `simple` | PointNet++ | 3 | 92,1 ± 0,2 % | 0,848 ± 0,002 | mur 0,875 ± 0,009<br>porte 0,841 ± 0,006<br>fenêtre 0,830 ± 0,006 |
| `complexe` | Classe majoritaire (référence) | — | 44,3 % | 0,111 | mur 0,000<br>toit 0,000<br>porte 0,000<br>fenêtre 0,443 |
| `complexe` | Maison la plus proche (référence) | — | 57,1 % | 0,495 | mur 0,398<br>toit 0,824<br>porte 0,464<br>fenêtre 0,293 |
| `complexe` | PointNet | 3 | 68,2 ± 1,7 % | 0,568 ± 0,008 | mur 0,376 ± 0,025<br>toit 0,921 ± 0,005<br>porte 0,398 ± 0,004<br>fenêtre 0,577 ± 0,036 |
| `complexe` | PointNet++ | 3 | 88,3 ± 0,7 % | 0,822 ± 0,009 | mur 0,721 ± 0,021<br>toit 0,941 ± 0,002<br>porte 0,823 ± 0,007<br>fenêtre 0,804 ± 0,008 |
<!-- RESULTATS:FIN -->

Les deux **références** n'apprennent rien : la première donne à tous les points la
classe la plus fréquente de l'entraînement ; la seconde cherche la maison
d'entraînement la plus ressemblante (distance de Chamfer) et recopie l'étiquette
du point le plus proche. C'est le niveau que les réseaux doivent dépasser. Quand
une ligne réunit plusieurs graines, elle donne la moyenne ± l'écart-type.

**PointNet++ l'emporte nettement** : sur `complexe`, il classe 88,3 % des points contre 68,2 %
pour PointNet, et ses trois entraînements s'écartent peu. PointNet dépasse à peine la maison la
plus proche sur `simple` (61,6 ± 1,8 % contre 61,5 %). L'erreur dominante de PointNet++ est un
point de mur rangé avec une fenêtre, que rien ne distingue par la couleur dans ce nuage.

![Une maison de test : vérité terrain à gauche, prédiction de PointNet++ à droite](results/complexe-pointnet2-graine0/prediction.gif)

Les 12 entraînements (2 jeux × 2 modèles × 3 graines, 100 époques) ont tourné sur un GPU
NVIDIA L40S. Une commande les relance, les évalue et met le tableau à jour :

```bash
bash scripts/benchmark.sh
python -m maison3d.baselines   # les références seules, sur CPU
```

Les chiffres de la première version du README (« 85 à 95 % de précision ») ne
venaient d'aucun script ni d'aucun modèle versionné : ils ont été retirés.

### Limites

- Les maisons sont **synthétiques**, sans bruit de capteur, sans occlusion et sans
  mobilier : ces scores ne disent rien des performances sur de vrais relevés 3D.
- Le test est petit : **15 maisons** (`simple`) et **29 maisons** (`complexe`).
  Quelques maisons difficiles suffisent à déplacer les scores.
- Entraînement et test viennent des mêmes générateurs : on mesure la
  généralisation à de nouvelles maisons du même type, pas à un autre style.

### Première version (archive)

L'image ci-dessous vient du dossier
`complexe/visualisation/matlab_results/` : un PointNet entraîné sur le jeu
`complexe` lors du stage. Le script d'entraînement et les poids de ce modèle ne
sont pas dans le dépôt ; elle n'est donc montrée qu'à titre qualitatif, sans
chiffre.

![Première version : vérité terrain, prédiction et erreurs sur une maison du jeu complexe](complexe/visualisation/matlab_results/preview_sample_000.png)

*De gauche à droite : vérité terrain, prédiction, points bien classés (vert) et
erreurs (rouge). Sur cette maison, le modèle classe surtout à tort des points de
mur en porte.*

## Installation

Python 3.10 ou plus récent.

```bash
git clone https://github.com/yanimohellebi26/reconnaissance_maison-nuage-de-points.git
cd reconnaissance_maison-nuage-de-points
pip install -r requirements.txt   # torch, numpy, matplotlib
```

Pour PyTorch avec CUDA, suivre d'abord les instructions de
[pytorch.org](https://pytorch.org/get-started/locally/).

## Utilisation

### Entraîner

```bash
python -m maison3d.train --dataset simple   --model pointnet2
python -m maison3d.train --dataset complexe --model pointnet --epochs 150 --class-weights
```

Options utiles : `--epochs` (100), `--batch-size` (8), `--lr` (1e-3),
`--num-points` (2048), `--class-weights` (perte pondérée par l'inverse de la
fréquence des classes), `--no-augment`, `--device` (`auto`, `cpu`, `cuda`).
Le meilleur modèle (mIoU de validation) est enregistré dans
`runs/<jeu>-<modèle>/best.pt`, avec `history.json` et `history.png`.

### Évaluer

```bash
python -m maison3d.evaluate --checkpoint runs/simple-pointnet2/best.pt --split test --gif
```

Produit dans `runs/simple-pointnet2/eval-test/` : `metrics.json` (scores globaux
et par maison), `predictions.npz` (points, vérité, prédictions), `confusion.png`,
une figure vérité / prédiction / erreurs pour les premières maisons et, avec
`--gif`, une animation. Le tirage des points est fixé par une graine : deux
évaluations du même modèle donnent les mêmes chiffres.

### Segmenter un nouveau nuage

```bash
python -m maison3d.predict --checkpoint runs/simple-pointnet2/best.pt \
    --input maison.xyz --out prediction
```

Entrée `.npz` (clé `points`) ou texte `.xyz` / `.txt` / `.csv` (colonnes x, y, z).
Tous les points sont étiquetés, quelle que soit la taille du nuage ; résultat
dans `prediction.npz` et `prediction.png`.

## Régénérer les données (Blender)

Les scripts de génération utilisent l'API Python de Blender (`bpy`) et
s'exécutent dans Blender, par exemple `blender --background --python <script>`.
Les dossiers d'entrée et de sortie sont écrits en dur à la fin des scripts de
génération (à adapter) ; la préparation du jeu complexe prend `--input_dir` et
`--output_dir`.

1. **simple** : `simple/generation/generate_house.py` (ou `generate_house2.py`)
   crée les fichiers `.blend`, puis
   `simple/generation/convert_to_pointcloud3features.py` les échantillonne en
   nuages de points étiquetés (`simple/data/pointclouds3features_npz/`).
2. **complexe** : `complexe/generemaison/maisonitalienne.py` crée les maisons,
   puis `complexe/preparation_données/pointnet_data_preparation.py` produit
   `complexe/data/dataset_4classes_150/`.
3. `python scripts/export_datasets.py` convertit ces sorties en
   `data/simple.npz` et `data/complexe.npz`.

Format compact (lisible sans `pickle`) : pour chaque split, tous les points
concaténés (`<split>_points`, float32), leurs labels (`<split>_labels`), les
bornes de chaque maison (`<split>_offsets`) et son nom (`<split>_names`) ; les
noms de classes dans `class_names`. Détails dans
[`maison3d/data.py`](maison3d/data.py).

## Structure

```
maison3d/                 paquet Python
├── models/               PointNet, PointNet++
├── data.py               format compact, Dataset, normalisation, augmentation
├── metrics.py            matrice de confusion, précision, IoU
├── viz.py                figures et GIF
├── train.py              python -m maison3d.train
├── evaluate.py           python -m maison3d.evaluate
├── baselines.py          python -m maison3d.baselines (références sans apprentissage)
└── predict.py            python -m maison3d.predict
data/                     jeux compacts simple.npz et complexe.npz
results/                  metrics.json à l'origine du tableau, prédictions sur les maisons de test
demo/                     page statique en français et en anglais (en/) qui relit les prédictions (maisons-3d.vercel.app)
scripts/                  export des données, figures du README, benchmark, tableau de résultats
docs/images/              figures du README (python scripts/make_figures.py)
notebooks/demo_colab.ipynb  démo Colab : entraînement, évaluation, prédictions
tests/                    tests pytest (lancés par la CI)
simple/generation/        génération Blender du jeu simple
complexe/                 génération Blender, préparation et visualisation MATLAB du jeu complexe
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest        # 35 tests, quelques secondes sur CPU
ruff check maison3d scripts tests
```

La CI GitHub Actions lance aussi un entraînement de deux époques et une
évaluation sur un sous-ensemble, pour vérifier les commandes de bout en bout.

## Technologies

Python · PyTorch · NumPy · Matplotlib · Blender (bpy) · pytest · GitHub Actions

## Licence

[MIT](LICENSE).
