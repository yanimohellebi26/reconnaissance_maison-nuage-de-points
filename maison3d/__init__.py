"""Segmentation sémantique de maisons synthétiques en nuages de points 3D.

Modules :

- ``maison3d.data`` : format compact ``.npz`` et ``Dataset`` PyTorch ;
- ``maison3d.models`` : PointNet et PointNet++ (PyTorch pur) ;
- ``maison3d.metrics`` : matrice de confusion, précision, IoU ;
- ``maison3d.viz`` : figures (nuages colorés par classe, matrice de confusion) ;
- ``maison3d.train`` / ``maison3d.evaluate`` / ``maison3d.predict`` : commandes.
"""

__version__ = "1.0.0"
