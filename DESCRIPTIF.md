# 3D House Recognition from Point Clouds

## Description

A deep learning pipeline that learns to recognise different architectural house styles from raw 3D point cloud data — no images, no textures, just clouds of XYZ coordinates. The system is trained on procedurally generated 3D house models and evaluated on held-out examples it has never seen.

## What it brings

3D scene understanding is a core challenge in autonomous navigation, urban planning, and building inspection. Training on synthetic procedural data makes the approach reproducible without requiring expensive real-world 3D scan datasets. The project demonstrates that PointNet-family architectures can generalise from clean synthetic geometry to recognise meaningful structural patterns.

## How it works

A Python generator creates diverse 3D house geometries (standard, complex, Italian-style) and exports them as point cloud arrays. PointNet and PointNet++ models are then trained on these arrays using PyTorch — they process each point independently and aggregate global shape features via symmetric functions, making them invariant to point ordering. Results are visualised using Matplotlib and optionally exported to MATLAB `.mat` format for further analysis.

## Status

✅ Pipeline complete — training, evaluation, and visualisation all functional.

## Tech Stack

`Python` · `PyTorch` · `PointNet` · `PointNet++` · `NumPy` · `Matplotlib`
