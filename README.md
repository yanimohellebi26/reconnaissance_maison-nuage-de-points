# Reconnaissance de Maisons — Nuages de Points 3D

[![CI](https://github.com/yanimohellebi26/reconnaissance_maison-nuage-de-points/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/reconnaissance_maison-nuage-de-points/actions/workflows/ci.yml)

Projet de **reconnaissance de formes architecturales** (maisons) à partir de **nuages de points 3D** en utilisant les réseaux **PointNet** et **PointNet++**.

## Fonctionnalités

- Génération procédurale de maisons 3D (`generate_house.py`, `generate_house2.py`)
- Entraînement PointNet / PointNet++ sur nuages de points
- Pipeline complet : données → entraînement → évaluation
- Export au format `.npz` et visualisation MATLAB / Matplotlib

## Structure

```
├── generate_house.py              # Génération de maisons 3D
├── generate_house2.py             # Variantes architecturales
├── maisoncomplexe.py / maisonitalienne.py
├── pointnet.py / pointnet2.py     # Architectures PointNet
├── train.py / train_pointnet.py   # Entraînement
├── evaluate_pointnet.py           # Évaluation des modèles
├── dataset.py                     # Dataset PyTorch
├── pointnet_dataloader.py         # DataLoader
├── visualiser_npz_matplotlib.py   # Visualisation
├── matlab_visualizer.py           # Export MATLAB
├── requirements.txt
└── preview_sample_*.png           # Aperçus des nuages générés
```

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

```bash
# Générer des données
python generate_house.py

# Entraîner PointNet
python train_pointnet.py

# Évaluer
python evaluate_pointnet.py
```

## Technologies

`Python` · `PyTorch` · `PointNet` · `PointNet++` · Nuages de points 3D
