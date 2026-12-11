# Jeu `simple` — génération Blender

Scripts de génération du jeu `simple` : 100 maisons (plans rectangulaires,
carrés, en L et en U) dont chaque point est étiqueté **mur** (0), **porte** (1)
ou **fenêtre** (2).

| Script | Rôle |
|---|---|
| `generation/generate_house.py`, `generation/generate_house2.py` | génèrent les maisons (`.blend`) |
| `generation/convert_to_pointcloud3features.py` | échantillonne les surfaces (tirage pondéré par l'aire des faces) et écrit un `.npz` étiqueté par maison, réparti en train / val / test (70 / 15 / 15) |
| `generation/export_pointcloud_npz.py` | variante à 2 classes (mur / ouverture), non utilisée par `maison3d` |
| `data/visualisations/visualiser_npz_matplotlib.py` | affiche un `.npz` |

Ces scripts utilisent l'API Python de Blender (`bpy`) et s'exécutent dans
Blender. Leur sortie est convertie en `data/simple.npz` par
`scripts/export_datasets.py` ; l'entraînement, l'évaluation et les résultats
sont décrits dans le [README principal](../README.md).
