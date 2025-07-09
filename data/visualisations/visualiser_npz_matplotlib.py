import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

def plot_pointcloud_npz(npz_path, title=None, elev=20, azim=45):
    data = np.load(npz_path)
    points = data['points']
    labels = data['labels']

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    # Couleurs : 0 = mur (gris), 1 = ouverture (rouge)
    colors = np.array([
        [0.5, 0.5, 0.5] if l == 0 else [1.0, 0.0, 0.0] for l in labels
    ])

    ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors, s=1)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title or os.path.basename(npz_path))
    plt.tight_layout()
    plt.show()

# Exemple d'utilisation
if __name__ == "__main__":
    npz_file = "/home/yani/Projets/IA/reconnaissance_maison/data/pointclouds3features_npz/train/realistic_house_008_rectangle.npz"
    plot_pointcloud_npz(npz_file)
