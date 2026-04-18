# Reconnaissance de Maisons par Nuages de Points 3D

## En une phrase
Système de **segmentation sémantique 3D** de bâtiments utilisant des réseaux de neurones sur nuages de points — capable d'identifier automatiquement les murs, toits, portes et fenêtres à partir d'un modèle 3D brut.

---

## Le problème résolu

Dans des domaines comme l'architecture, le BIM ou la robotique, on veut comprendre automatiquement la structure d'un bâtiment à partir de sa représentation 3D. Ce projet répond à la question : **comment un modèle d'IA peut-il "lire" un bâtiment en 3D et en identifier les composants architecturaux ?**

---

## Ce que fait le projet

Le pipeline complet va de la génération des données jusqu'à l'inférence :

1. **Génération de données synthétiques** — Des maisons 3D sont générées procéduralement avec Blender (plans rectangulaires, en L, en U…) et des modèles réalistes de maisons italiennes (villas, townhouses) sont également utilisés.
2. **Conversion en nuages de points** — Les meshes 3D sont échantillonnés sur leur surface pour produire des nuages de points labellisés point par point.
3. **Entraînement** — Deux modèles de deep learning sont entraînés pour segmenter chaque point selon sa classe architecturale.
4. **Évaluation** — Visualisation 3D des prédictions, matrice de confusion, score IoU (Jaccard).

### Deux versions du projet

| | Simple | Complexe |
|---|---|---|
| Classes | 3 (murs, portes, fenêtres) | 4 (murs, toit, portes, fenêtres) |
| Données | Maisons générées procéduralement | Maisons italiennes réalistes |
| Modèles | PointNet & PointNet++ | PointNet++ |

---

## Stack technique

| Catégorie | Outils |
|---|---|
| Deep Learning | **PyTorch**, PointNet, PointNet++ |
| 3D / Données | **Blender** (bpy), NumPy (`.npz`) |
| Data science | scikit-learn (StandardScaler, IoU, confusion matrix) |
| Visualisation | Matplotlib (scatter 3D), MATLAB |
| Langage | Python 3 |

---

## Architecture des modèles

- **PointNet** : T-Net pour alignement spatial → convolutions 1D → global max pooling → classification point par point (segmentation)
- **PointNet++** : Set Abstraction (sous-échantillonnage hiérarchique + grouping local) → Feature Propagation (interpolation) → segmentation fine

Les deux modèles prennent en entrée un nuage de **2048 points (x, y, z)** et retournent un label de classe pour chacun.

---

## Ce qui est notable pour un recruteur

- **Maîtrise du pipeline ML de bout en bout** : génération de données → preprocessing → entraînement → évaluation, sans dataset public — tout est construit from scratch.
- **Implémentation manuelle de PointNet et PointNet++** en PyTorch, architectures de référence en traitement de nuages de points 3D.
- **Manipulation d'un environnement 3D atypique** : scripting Blender (bpy) pour générer et exporter des données synthétiques.
- **Deux niveaux de complexité** gérés : version simple avec données synthétiques + version complexe avec modèles 3D réalistes et 4 classes.
- **Projet réalisé dans le cadre d'un stage** en reconnaissance de formes architecturales par deep learning.

---

## Applications potentielles

- Analyse automatique de plans BIM
- Navigation robotique en intérieur
- Réalité augmentée (reconnaissance d'espaces)
- Traitement automatisé de scans LiDAR de bâtiments
