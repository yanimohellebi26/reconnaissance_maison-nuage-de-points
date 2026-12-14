# 3D House Recognition from Point Clouds

## Tagline
Point-wise segmentation of 3D houses (walls, doors, windows, roof) from raw point clouds with PointNet and PointNet++.

## Description
A deep learning pipeline that labels every point of a 3D house point cloud as wall, door, window or roof. Includes procedural 3D house generation with Blender (simple and Italian-style variants), two versioned datasets, and train / evaluate / predict commands for PointNet and PointNet++.

## Motivation
Showing that PointNet-family architectures can learn architectural structure from synthetic geometry — relevant to BIM, building inspection, indoor robotics and 3D scene understanding.

## Tech Stack
- **Language**: Python
- **AI/ML**: PyTorch, PointNet, PointNet++ (pure PyTorch, no CUDA extension)
- **Data**: Blender (bpy) procedural generation, NumPy
- **Visualization**: Matplotlib (3D scatter, confusion matrix, GIF)
- **Quality**: pytest, ruff, GitHub Actions

## Key Features
- Procedural 3D house generation in Blender (rectangular, L, U plans; Italian villas, townhouses, farmhouses, palazzi)
- Two datasets shipped in compact form: `simple` (3 classes) and `complexe` (4 classes)
- PointNet and PointNet++ for point-wise segmentation
- `python -m maison3d.train / evaluate / predict` with per-class IoU and confusion matrix
- Tests and CI

## Skills Demonstrated
- 3D deep learning (PointNet, PointNet++)
- Point cloud processing and semantic segmentation
- Procedural data generation for ML training
- PyTorch model development, testing and CI

## Category
`AI/ML` · `3D Computer Vision` · `Deep Learning`

## Status
Pipeline tested; benchmark metrics not yet published.

## Links
- GitHub: https://github.com/yanimohellebi26/reconnaissance_maison-nuage-de-points
