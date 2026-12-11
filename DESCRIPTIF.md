# 3D House Recognition from Point Clouds

## Description

Point-wise semantic segmentation of 3D houses: given a raw point cloud (XYZ coordinates only — no images, no colours), the model labels every point as wall, door, window or roof. Houses are generated procedurally with Blender, sampled into labelled point clouds, and learned by PointNet and PointNet++ in PyTorch.

## What it brings

3D scene understanding is a core challenge in building inspection, BIM and indoor robotics. Training on synthetic procedural data makes the approach reproducible without expensive real-world scans. The repository ships both datasets in a compact form, so training and evaluation run without Blender.

## How it works

Blender scripts generate two datasets: `simple` (100 houses, 3 classes: wall, door, window) and `complexe` (185 Italian-style houses, 4 classes: wall, roof, door, window). Surfaces are sampled into ~2,048 labelled points per house. PointNet and PointNet++ (rewritten in pure PyTorch, no CUDA extension) are trained with `python -m maison3d.train`, evaluated with `python -m maison3d.evaluate` (accuracy, per-class IoU, confusion matrix, figures) and applied to new clouds with `python -m maison3d.predict`.

## Status

Training, evaluation and inference commands are tested (pytest + GitHub Actions). Benchmark metrics for the current version have not been published yet.

## Tech Stack

`Python` · `PyTorch` · `PointNet` · `PointNet++` · `NumPy` · `Matplotlib` · `Blender`
