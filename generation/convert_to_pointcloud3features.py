import bpy
import bmesh
import numpy as np
import os
import random
from pathlib import Path
import mathutils

class BlenderToPointCloud:
    """
    Convertit les fichiers Blender (.blend) en nuages de points pour l'entraînement.
    Crée des datasets train/test/val avec labels de segmentation.
    """
    
    def __init__(self, density=1000, max_points=50000):
        self.density = density
        self.max_points = max_points
        
        # Labels de segmentation
        self.label_mapping = {
            'Wall': 0,      # Murs
            'Door': 1,      # Portes  
            'Window': 2     # Fenêtres
        }
        
        # Couleurs RGB correspondantes pour vérification visuelle
        self.color_mapping = {
            0: [0.7, 0.7, 0.7],  # Gris pour murs
            1: [0.0, 1.0, 0.0],  # Vert pour portes
            2: [0.0, 0.0, 1.0]   # Bleu pour fenêtres
        }
    
    def clear_scene(self):
        bpy.ops.object.select_all(action='SELECT')
        bpy.ops.object.delete(use_global=False)
    
    def load_blend_file(self, filepath):
        try:
            # Nettoyage de la scène
            self.clear_scene()
            
            # Chargement du fichier
            bpy.ops.wm.open_mainfile(filepath=filepath)
            
            print(f"Fichier chargé: {filepath}")
            return True
            
        except Exception as e:
            print(f"Erreur lors du chargement de {filepath}: {e}")
            return False
    
    def get_object_label(self, obj_name):
        obj_name_lower = obj_name.lower()
        
        if 'door' in obj_name_lower:
            return self.label_mapping['Door']
        elif 'window' in obj_name_lower:
            return self.label_mapping['Window']
        elif 'wall' in obj_name_lower:
            return self.label_mapping['Wall']
        else:
            # Par défaut, considérer comme un mur
            return self.label_mapping['Wall']
    
    def sample_points_from_mesh(self, obj, num_points):
        """
        Échantillonne des points sur la surface d'un mesh.
        """
        # Création d'une copie bmesh pour l'échantillonnage
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.transform(obj.matrix_world)  # Application des transformations
        
        # Triangulation pour assurer des faces valides
        bmesh.ops.triangulate(bm, faces=bm.faces)
        bm.faces.ensure_lookup_table()
        
        if len(bm.faces) == 0:
            print(f"Attention: Objet {obj.name} sans faces valides")
            bm.free()
            return np.array([]).reshape(0, 3)
        
        # Calcul des aires des faces pour échantillonnage pondéré
        face_areas = [face.calc_area() for face in bm.faces]
        total_area = sum(face_areas)
        
        if total_area == 0:
            print(f"Attention: Aire totale nulle pour {obj.name}")
            bm.free()
            return np.array([]).reshape(0, 3)
        
        # Normalisation des probabilités
        face_probabilities = [area / total_area for area in face_areas]
        
        points = []
        
        for _ in range(num_points):
            # Sélection aléatoire d'une face selon sa probabilité
            face_idx = np.random.choice(len(bm.faces), p=face_probabilities)
            face = bm.faces[face_idx]
            
            # Échantillonnage d'un point aléatoire sur la face
            # Utilisation de coordonnées barycentriques
            r1 = random.random()
            r2 = random.random()
            
            # Assurer que le point reste dans le triangle
            if r1 + r2 > 1:
                r1 = 1 - r1
                r2 = 1 - r2
            
            # Calcul du point sur la face triangulaire
            if len(face.verts) >= 3:
                v0 = face.verts[0].co
                v1 = face.verts[1].co
                v2 = face.verts[2].co
                
                # Coordonnées barycentriques
                point = v0 + r1 * (v1 - v0) + r2 * (v2 - v0)
                points.append([point.x, point.y, point.z])
        
        bm.free()
        return np.array(points)
    
    def extract_pointcloud_from_scene(self):
        all_points = []
        all_labels = []
        all_colors = []
        
        # Parcours de tous les objets mesh de la scène
        mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
        
        if not mesh_objects:
            print("Aucun objet mesh trouvé dans la scène")
            return np.array([]).reshape(0, 3), np.array([]), np.array([]).reshape(0, 3)
        
        # Calcul du nombre de points par objet
        points_per_object = max(1, self.density // len(mesh_objects))
        
        for obj in mesh_objects:
            print(f"Traitement de l'objet: {obj.name}")
            
            # Échantillonnage des points sur l'objet
            points = self.sample_points_from_mesh(obj, points_per_object)
            
            if len(points) > 0:
                # Détermination du label
                label = self.get_object_label(obj.name)
                
                # Ajout des points, labels et couleurs
                all_points.append(points)
                all_labels.extend([label] * len(points))
                
                # Couleur correspondant au label
                color = self.color_mapping[label]
                all_colors.extend([color] * len(points))
        
        if not all_points:
            print("Aucun point extrait")
            return np.array([]).reshape(0, 3), np.array([]), np.array([]).reshape(0, 3)
        
        # Concaténation de tous les points
        points = np.vstack(all_points)
        labels = np.array(all_labels)
        colors = np.array(all_colors)
        
        # Limitation du nombre de points si nécessaire
        if len(points) > self.max_points:
            indices = np.random.choice(len(points), self.max_points, replace=False)
            points = points[indices]
            labels = labels[indices]
            colors = colors[indices]
        
        print(f"Nuage de points extrait: {len(points)} points")
        print(f"Distribution des labels: {np.bincount(labels)}")
        
        return points, labels, colors
    
    def save_pointcloud(self, points, labels, colors, output_path):
        try:
            # Sauvegarde avec métadonnées
            np.savez_compressed(
                output_path,
                points=points.astype(np.float32),
                labels=labels.astype(np.int32),
                colors=colors.astype(np.float32),
                label_mapping=self.label_mapping,
                num_classes=len(self.label_mapping)
            )
            
            print(f"Nuage de points sauvegardé: {output_path}")
            
        except Exception as e:
            print(f"Erreur lors de la sauvegarde: {e}")
    
    def convert_blend_file(self, blend_path, output_path):
        if not self.load_blend_file(blend_path):
            return False
        
        points, labels, colors = self.extract_pointcloud_from_scene()
        
        if len(points) == 0:
            print(f"Aucun point extrait de {blend_path}")
            return False
        
        self.save_pointcloud(points, labels, colors, output_path)
        return True
    
    def process_dataset(self, input_dir, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        # Vérification des ratios
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Les ratios doivent sommer à 1.0"
        
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        
        # Création des dossiers de sortie
        for split in ['train', 'val', 'test']:
            (output_path / split).mkdir(parents=True, exist_ok=True)
        
        # Recherche de tous les fichiers .blend
        blend_files = list(input_path.glob("*.blend"))
        
        if not blend_files:
            print(f"Aucun fichier .blend trouvé dans {input_dir}")
            return
        
        print(f"Trouvé {len(blend_files)} fichiers .blend")
        
        # Division en train/val/test
        random.shuffle(blend_files)
        
        n_train = int(len(blend_files) * train_ratio)
        n_val = int(len(blend_files) * val_ratio)
        
        train_files = blend_files[:n_train]
        val_files = blend_files[n_train:n_train + n_val]
        test_files = blend_files[n_train + n_val:]
        
        print(f"Division: {len(train_files)} train, {len(val_files)} val, {len(test_files)} test")
        
        # Conversion des fichiers
        splits = {
            'train': train_files,
            'val': val_files,
            'test': test_files
        }
        
        for split_name, file_list in splits.items():
            print(f"\nTraitement du split {split_name}...")
            
            for i, blend_file in enumerate(file_list):
                print(f"  Fichier {i+1}/{len(file_list)}: {blend_file.name}")
                
                # Nom de sortie
                output_file = output_path / split_name / f"{blend_file.stem}.npz"
                
                # Conversion
                success = self.convert_blend_file(str(blend_file), str(output_file))
                
                if not success:
                    print(f"    Échec de la conversion de {blend_file.name}")
        
        # Statistiques finales
        self.print_dataset_stats(output_path)
    

def main():

    # Configuration
    input_directory = "/home/yani/Projets/IA/reconnaissance_maison/data/raw_blend"
    output_directory = "/home/yani/Projets/IA/reconnaissance_maison/data/pointclouds3features_npz"
    
    # Paramètres de conversion
    density = 2000      # Points par maison
    max_points = 10000  # Limite maximale
    
    # Création du convertisseur
    converter = BlenderToPointCloud(density=density, max_points=max_points)
    
    # Conversion du dataset complet
    converter.process_dataset(
        input_dir=input_directory,
        output_dir=output_directory,
        train_ratio=0.7,   # 70% pour l'entraînement
        val_ratio=0.15,    # 15% pour la validation
        test_ratio=0.15    # 15% pour les tests
    )

if __name__ == "__main__":
    main()