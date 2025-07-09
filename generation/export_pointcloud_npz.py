import bpy
import bmesh
import numpy as np
import os
import random


def sample_surface(obj, num_points=3000):
    """
    Échantillonne des points sur la surface d'un objet Blender.
    """
    mesh = obj.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()

    areas = [f.calc_area() for f in bm.faces]
    area_total = sum(areas)
    points = []

    for _ in range(num_points):
        face = random.choices(bm.faces, weights=areas)[0]
        u = random.random()
        v = random.random()
        if u + v > 1:
            u = 1 - u
            v = 1 - v
        w = 1 - u - v
        vert = face.verts
        pt = (w * vert[0].co + u * vert[1].co + v * vert[2].co)
        pt_world = obj.matrix_world @ pt
        points.append(pt_world[:])

    bm.free()
    return np.array(points)


def get_label_from_material(obj):
    """
    Retourne un label basé sur le nom du matériau de l'objet.
    """
    if obj.data.materials:
        mat_name = obj.data.materials[0].name.lower()
        if "wall" in mat_name:
            return 0
        elif "opening" in mat_name:
            return 1
    return -1  # ignore


def extract_pointcloud_from_blend(blend_path, output_npz, num_points_per_object=3000):
    """
    Ouvre un fichier .blend, extrait les points et labels, et sauvegarde en .npz
    """
    bpy.ops.wm.open_mainfile(filepath=blend_path)

    all_points = []
    all_labels = []

    for obj in bpy.data.objects:
        if obj.type != 'MESH':
            continue
        label = get_label_from_material(obj)
        if label == -1:
            continue
        pts = sample_surface(obj, num_points_per_object)
        all_points.append(pts)
        all_labels.append(np.full(len(pts), label))

    if all_points:
        all_points = np.concatenate(all_points, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        np.savez(output_npz, points=all_points, labels=all_labels)
        print(f" Export : {output_npz} ({len(all_points)} points)")
    else:
        print(f" Aucun point extrait de {blend_path}")


# 🏠 TRAITEMENT EN LOT DE TOUS LES .BLEND
def batch_process_all_blend(input_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    blend_files = [f for f in os.listdir(input_dir) if f.endswith(".blend")]
    for f in blend_files:
        blend_path = os.path.join(input_dir, f)
        output_name = f.replace(".blend", ".npz")
        output_path = os.path.join(output_dir, output_name)
        extract_pointcloud_from_blend(blend_path, output_path)


# 🔧 UTILISATION PRINCIPALE
if __name__ == "__main__":
    INPUT_DIR = "/home/yani/Projets/IA/reconnaissance_maison/data/raw_blend"
    OUTPUT_DIR = "/home/yani/Projets/IA/reconnaissance_maison/data/pointclouds_npz/train"
    batch_process_all_blend(INPUT_DIR, OUTPUT_DIR)
