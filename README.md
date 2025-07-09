# Reconnaissance de Maisons par Nuages de Points

Ce projet implémente un système de **segmentation sémantique** de plans de maisons en utilisant des **réseaux de neurones sur nuages de points** (PointNet et PointNet++). Le système génère automatiquement des maisons 3D avec Blender, les convertit en nuages de points, puis entraîne des modèles d'IA pour identifier les différents éléments architecturaux.

##  Objectif du Projet

L'objectif est de développer un modèle capable de **segmenter automatiquement** les éléments d'un plan de maison en 3 catégories principales :
- **Murs** (label 0) - Couleur grise
- **Portes** (label 1) - Couleur verte  
- **Fenêtres** (label 2) - Couleur bleue

##  Architecture du Projet

```
reconnaissance_maison/
├──  generation/          # Scripts de génération de données
├──  models/              # Architectures des réseaux de neurones
├──  training/            # Scripts d'entraînement et évaluation
├──  data/                # Datasets et données générées
├──  checkpoints/         # Modèles sauvegardés
├── requirements.txt        # Dépendances Python
└── README.md              # Ce fichier
```

##  Description des Modules

###  **Generation** (`/generation/`)

Module responsable de la création du dataset synthétique :

#### `generate_house.py` & `generate_house2.py`
- **Rôle** : Génération procédurale de maisons 3D avec Blender
- **Fonctionnalités** :
  - Création de plans rectangulaires et en L
  - Placement réaliste de portes et fenêtres
  - Respect des contraintes architecturales (dimensions, espacements)
  - Export au format `.blend`
- **Sortie** : 100 fichiers `.blend` dans `data/raw_blend/`

#### `export_pointcloud_npz.py`
- **Rôle** : Conversion des fichiers Blender en nuages de points
- **Fonctionnalités** :
  - Échantillonnage de points sur les surfaces des meshes
  - Attribution des labels selon les matériaux
  - Export au format `.npz` (NumPy)
- **Sortie** : Dataset structuré train/val/test

#### `convert_to_pointcloud3features.py`
- **Rôle** : Version avancée avec 3 features par point (x, y, z)
- **Améliorations** :
  - Échantillonnage pondéré par aire des faces
  - Gestion des couleurs pour validation visuelle
  - Division automatique train/val/test

###  **Models** (`/models/`)

Implémentations des architectures de réseaux de neurones :

#### `pointnet.py`
- **Architecture** : PointNet original pour segmentation
- **Composants** :
  - T-Net pour transformation spatiale
  - Convolutions 1D + BatchNorm
  - Global feature extraction
  - Point-wise classification
- **Classes** : 2 (murs, ouvertures)

#### `pointnet2.py`
- **Architecture** : PointNet++ avec hiérarchie multi-échelle
- **Composants** :
  - Set Abstraction (SA) layers
  - Feature Propagation (FP) layers  
  - Sampling + Grouping + MLP
- **Classes** : 3 (murs, portes, fenêtres)

###  **Training** (`/training/`)

Scripts d'entraînement et d'évaluation pour chaque modèle :

#### PointNet (`/training/train_pointnet/`)
- `dataset.py` : Classe Dataset PyTorch pour chargement des données
- `train_pointnet.py` : Boucle d'entraînement avec validation
- `evaluate_pointnet.py` : Évaluation et visualisation 3D

#### PointNet++ (`/training/train-pointnet++/`)
- `dataset.py` : Dataset adapté pour PointNet++
- `train.py` : Entraînement avec sauvegarde du meilleur modèle
- `evaluate_pointnet2.py` : Évaluation complète avec métriques IoU

###  **Data** (`/data/`)

Structure du dataset :

```
data/
├── raw_blend/              # Fichiers Blender générés (100 maisons)
├── raw_blend2/             # Version alternative
├── pointclouds_npz/        # Dataset principal (2 classes)
│   ├── train/              # 70% - Entraînement
│   ├── val/                # 15% - Validation
│   └── test/               # 15% - Test
├── pointclouds3features_npz/  # Dataset avancé (3 classes)
└── visualisations/         # Rendus et captures
```

###  **Checkpoints** (`/checkpoints/`)

Modèles entraînés sauvegardés :

```
checkpoints/
├── run_pointnet/           # Modèles PointNet (epochs 1-66+)
├── run_pointnet2/          # Modèles PointNet++
├── run_01/                 # Expérimentations précédentes
└── run_02/
```

##  Utilisation

### 1. Génération du Dataset
```bash
# Génération des maisons 3D
cd generation/
python generate_house.py

# Conversion en nuages de points
python export_pointcloud_npz.py
```

### 2. Entraînement des Modèles
```bash
# PointNet
cd training/train_pointnet/
python train_pointnet.py

# PointNet++
cd training/train-pointnet++/
python train.py
```

### 3. Évaluation
```bash
# Évaluation PointNet++
cd training/train-pointnet++/
python evaluate_pointnet2.py
```

##  Résultats

### Performances Typiques
- **PointNet** : ~85-90% d'accuracy sur 2 classes
- **PointNet++** : ~90-95% d'accuracy sur 3 classes
- **Métriques** : Accuracy globale, IoU par classe, matrice de confusion

### Visualisations
- Nuages de points colorés par classe
- Comparaison prédiction vs vérité terrain
- Matrices de confusion
- Graphiques IoU par classe

##  Technologies Utilisées

- **Blender** : Génération 3D procédurale avec Python API
- **PyTorch** : Framework deep learning
- **NumPy** : Manipulation des données numériques
- **Matplotlib** : Visualisations 2D/3D
- **scikit-learn** : Métriques d'évaluation
- **pointnet2_ops** : Opérations optimisées PointNet++

##  Pipeline Complet

1. **Génération** → Création de maisons 3D avec Blender
2. **Conversion** → Extraction de nuages de points étiquetés
3. **Préparation** → Division train/val/test + normalisation
4. **Entraînement** → Optimisation des modèles PointNet/PointNet++
5. **Évaluation** → Métriques de performance + visualisations
6. **Déploiement** → Modèles prêts pour l'inférence

##  Applications Potentielles

- **Architecture** : Analyse automatique de plans
- **Robotique** : Navigation en intérieur
- **Réalité Augmentée** : Reconnaissance d'espaces
- **BIM** : Traitement de modèles 3D de bâtiments

---

*Projet développé pour durant mon stage  en reconnaissance de formes architecturales par deep learning sur nuages de points.*
