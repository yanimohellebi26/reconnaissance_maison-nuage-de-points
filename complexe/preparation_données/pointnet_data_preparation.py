import bpy
import bmesh
import numpy as np
import os
import json
import random
from mathutils import Vector
import pickle
from sklearn.preprocessing import StandardScaler
from collections import defaultdict
import argparse
import math
import time

class PointNetDataPreparator:    
    def __init__(self, num_points=2048, normalize=True):
        self.num_points = num_points
        self.normalize = normalize
        
        # Dictionnaire des labels de segmentation - 4 CLASSES
        self.label_mapping = {
            'walls': 0,
            'roof': 1,
            'doors': 2,
            'windows': 3
        }
        
        # Couleurs pour la visualisation
        self.label_colors = {
            0: [0.8, 0.6, 0.4],
            1: [0.7, 0.25, 0.15],
            2: [0.3, 0.2, 0.1],
            3: [0.5, 0.7, 0.9]
        }
        
        # Noms lisibles des classes
        self.label_names = {
           0: "walls",
           1: "roof",
           2: "doors",
           3: "windows"
        }
        
        self.scaler = StandardScaler() if normalize else None
        
    def load_blender_file(self, filepath):
        """
        Charge un fichier Blender et retourne les objets mesh organisés par catégorie.
        """
        print(f"Chargement: {filepath}")
        
        bpy.ops.wm.read_factory_settings(use_empty=True)
        
        try:
            bpy.ops.wm.open_mainfile(filepath=filepath)
        except Exception as e:
            print(f"Erreur chargement {filepath}: {e}")
            return {}
        
        house_objects = {
            'walls': [],
            'roof': [],
            'doors': [],
            'windows': []
        }
        
        for obj in bpy.context.scene.objects:
            if obj.type == 'MESH' and obj.data and obj.data.vertices:
                if 'ExtWall' in obj.name or 'IntWall' in obj.name:
                    house_objects['walls'].append(obj)
                elif 'Roof' in obj.name:
                    house_objects['roof'].append(obj)
                elif 'Door' in obj.name:
                    house_objects['doors'].append(obj)
                elif 'Window' in obj.name:
                    house_objects['windows'].append(obj)
        
        print(f"Objets trouvés:")
        for category, objects in house_objects.items():
            print(f"  {category}: {len(objects)} objets")
            
        return house_objects
    
    def extract_points_from_object(self, obj, num_points_target):
        """
        Extrait des points 3D depuis un objet Blender mesh.
        """
        if not obj.data or not obj.data.vertices:
            print(f"Objet {obj.name} sans données mesh")
            return np.array([[0, 0, 0]] * num_points_target)
        
        bm = bmesh.new()
        
        try:
            bm.from_mesh(obj.data)
            bm.transform(obj.matrix_world)
            bm.normal_update()
            
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table() 
            bm.faces.ensure_lookup_table()
            
            if bm.faces:
                bmesh.ops.triangulate(bm, faces=bm.faces)
                bm.verts.ensure_lookup_table()
                bm.edges.ensure_lookup_table()
                bm.faces.ensure_lookup_table()
            
            points = []
            
            # Échantillonnage basé sur l'aire des faces
            if bm.faces and len(bm.faces) > 0:
                face_areas = []
                valid_faces = []
                
                for face in bm.faces:
                    if len(face.verts) >= 3:
                        area = face.calc_area()
                        if area > 1e-8:
                            face_areas.append(area)
                            valid_faces.append(face)
                
                if valid_faces and face_areas:
                    total_area = sum(face_areas)
                    
                    if total_area > 1e-8:
                        face_probabilities = [area / total_area for area in face_areas]
                        
                        for _ in range(num_points_target):
                            try:
                                face_idx = np.random.choice(len(valid_faces), p=face_probabilities)
                                face = valid_faces[face_idx]
                                
                                if len(face.verts) >= 3:
                                    r1, r2 = random.random(), random.random()
                                    if r1 + r2 > 1:
                                        r1, r2 = 1 - r1, 1 - r2
                                    r3 = 1 - r1 - r2
                                    
                                    point = (r1 * face.verts[0].co + 
                                            r2 * face.verts[1].co + 
                                            r3 * face.verts[2].co)
                                    
                                    points.append([point.x, point.y, point.z])
                                    
                            except (IndexError, ValueError) as e:
                                if bm.verts:
                                    vert = random.choice(bm.verts)
                                    points.append([vert.co.x, vert.co.y, vert.co.z])
            
            # Fallback sur les vertices
            if len(points) < num_points_target and bm.verts:
                needed_points = num_points_target - len(points)
                verts_list = list(bm.verts)
                
                for _ in range(needed_points):
                    if verts_list:
                        vert = random.choice(verts_list)
                        points.append([vert.co.x, vert.co.y, vert.co.z])
            
            # Duplication avec bruit si nécessaire
            while len(points) < num_points_target:
                if points:
                    point_to_duplicate = random.choice(points)
                    noise = [random.gauss(0, 0.01) for _ in range(3)]
                    new_point = [point_to_duplicate[i] + noise[i] for i in range(3)]
                    points.append(new_point)
                else:
                    points.append([0.0, 0.0, 0.0])
            
        except Exception as e:
            print(f"Erreur extraction {obj.name}: {e}")
            points = [[0.0, 0.0, 0.0]] * num_points_target
            
        finally:
            bm.free()
        
        # Assurer le bon nombre de points
        if len(points) > num_points_target:
            points = points[:num_points_target]
        elif len(points) < num_points_target:
            while len(points) < num_points_target:
                if points:
                    points.append(random.choice(points))
                else:
                    points.append([0.0, 0.0, 0.0])
        
        return np.array(points)
    
    def process_house(self, house_objects):
        """
        Traite une maison complète et génère les données pour PointNet.
        """
        all_points = []
        all_labels = []
        
        total_objects = sum(len(objects) for objects in house_objects.values())
        
        if total_objects == 0:
            print("Aucun objet trouvé")
            default_points = np.zeros((self.num_points, 3))
            default_labels = np.zeros(self.num_points, dtype=int)
            return default_points, default_labels
        
        # Attribution des points par catégorie
        points_per_category = {}
        remaining_points = self.num_points
        
        categories_with_objects = [(cat, objs) for cat, objs in house_objects.items() if objs]
        
        if not categories_with_objects:
            print("Aucune catégorie avec objets")
            default_points = np.random.random((self.num_points, 3)) * 10
            default_labels = np.zeros(self.num_points, dtype=int)
            return default_points, default_labels
        
        # Attribution minimale
        min_points_per_category = max(50, self.num_points // (len(categories_with_objects) * 3))
        
        for category, objects in categories_with_objects:
            allocation = min(min_points_per_category, remaining_points // len(categories_with_objects))
            points_per_category[category] = allocation
            remaining_points -= allocation
        
        # Distribution du reste
        if remaining_points > 0 and categories_with_objects:
            for i, (category, objects) in enumerate(categories_with_objects):
                if i == len(categories_with_objects) - 1:
                    points_per_category[category] += remaining_points
                else:
                    weight = len(objects)
                    
                    if category in ['doors', 'windows']:
                        weight *= 2
                    elif category == 'roof':
                        weight *= 1.5
                    
                    total_weight = sum(
                        len(objs) * (2 if cat in ['doors', 'windows'] else 1.5 if cat == 'roof' else 1)
                        for cat, objs in categories_with_objects
                    )
                    
                    proportion = weight / total_weight
                    additional_points = int(remaining_points * proportion)
                    points_per_category[category] += additional_points
                    remaining_points -= additional_points
        
        # Assurer minimum pour chaque catégorie
        for category, objects in house_objects.items():
            if objects and category not in points_per_category:
                points_per_category[category] = 20
            elif not objects:
                points_per_category[category] = 0
        
        print(f"Distribution points: {points_per_category}")
        
        # Extraction des points
        for category, objects in house_objects.items():
            if not objects or points_per_category.get(category, 0) == 0:
                continue
                
            category_points = points_per_category[category]
            points_per_object = max(1, category_points // len(objects))
            category_label = self.label_mapping[category]
            
            category_all_points = []
            successful_extractions = 0
            
            for obj in objects:
                try:
                    obj_points = self.extract_points_from_object(obj, points_per_object)
                    if len(obj_points) > 0 and not np.all(obj_points == 0):
                        category_all_points.extend(obj_points)
                        successful_extractions += 1
                except Exception as e:
                    print(f"Erreur extraction {obj.name}: {e}")
                    continue
            
            if category_all_points and successful_extractions > 0:
                category_all_points = np.array(category_all_points)
                
                if len(category_all_points) > category_points:
                    indices = np.random.choice(len(category_all_points), 
                                             category_points, replace=False)
                    category_all_points = category_all_points[indices]
                elif len(category_all_points) < category_points:
                    indices = np.random.choice(len(category_all_points), 
                                             category_points, replace=True)
                    category_all_points = category_all_points[indices]
                
                all_points.extend(category_all_points)
                all_labels.extend([category_label] * len(category_all_points))
                
                print(f"  {category}: {len(category_all_points)} points")
            else:
                print(f"  {category}: Aucun point valide")
        
        if not all_points:
            print("Aucun point extrait")
            default_points = np.random.random((self.num_points, 3)) * 10
            default_labels = np.zeros(self.num_points, dtype=int)
            return default_points, default_labels
        
        points = np.array(all_points)
        labels = np.array(all_labels)
        
        # Ajustement final
        if len(points) != self.num_points:
            print(f"Ajustement: {len(points)} -> {self.num_points}")
            
            if len(points) < self.num_points:
                needed = self.num_points - len(points)
                indices = np.random.choice(len(points), needed, replace=True)
                points = np.vstack([points, points[indices]])
                labels = np.hstack([labels, labels[indices]])
            else:
                indices = np.random.choice(len(points), self.num_points, replace=False)
                points = points[indices]
                labels = labels[indices]
        
        return points, labels
    
    def normalize_points(self, points):
        """
        Normalise les coordonnées des points pour PointNet.
        """
        if not self.normalize or len(points) == 0:
            return points
        
        try:
            if np.all(points == points[0]):
                print("Tous les points identiques")
                return points
            
            centroid = np.mean(points, axis=0)
            points_centered = points - centroid
            
            distances = np.linalg.norm(points_centered, axis=1)
            max_distance = np.max(distances)
            
            if max_distance > 1e-8:
                points_normalized = points_centered / max_distance
            else:
                print("Distance max trop petite")
                points_normalized = points_centered
                
            return points_normalized
            
        except Exception as e:
            print(f"Erreur normalisation: {e}")
            return points
    
    def prepare_dataset(self, input_dir, output_dir, train_ratio=0.8, val_ratio=0.1):
        """
        Prépare le dataset complet pour l'entraînement PointNet.
        """
        start_time = time.time()
        
        print(f"Préparation dataset depuis: {input_dir}")
        print(f"Sortie vers: {output_dir}")
        print(f"Configuration: {self.num_points} points, 4 classes")
        
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'train'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'val'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'test'), exist_ok=True)
        
        blend_files = [f for f in os.listdir(input_dir) if f.endswith('.blend')]
        print(f"Trouvé {len(blend_files)} fichiers .blend")
        
        if not blend_files:
            print("Aucun fichier .blend trouvé")
            return
        
        random.shuffle(blend_files)
        
        # Division train/val/test
        n_total = len(blend_files)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        n_test = n_total - n_train - n_val
        
        train_files = blend_files[:n_train]
        val_files = blend_files[n_train:n_train + n_val]
        test_files = blend_files[n_train + n_val:]
        
        print(f"Division dataset:")
        print(f"  Train: {len(train_files)} ({train_ratio*100:.1f}%)")
        print(f"  Val: {len(val_files)} ({val_ratio*100:.1f}%)")
        print(f"  Test: {len(test_files)} ({(1-train_ratio-val_ratio)*100:.1f}%)")
        
        splits = {
            'train': train_files,
            'val': val_files,
            'test': test_files
        }
        
        dataset_stats = {
            'total_samples': 0,
            'label_distribution': defaultdict(int),
            'points_per_sample': self.num_points,
            'num_classes': len(self.label_mapping),
            'successful_files': 0,
            'failed_files': 0
        }
        
        for split_name, files in splits.items():
            print(f"\nTraitement '{split_name}'...")
            split_dir = os.path.join(output_dir, split_name)
            
            split_data = []
            split_stats = defaultdict(int)
            successful_files = 0
            failed_files = 0
            
            for i, filename in enumerate(files):
                filepath = os.path.join(input_dir, filename)
                
                try:
                    house_objects = self.load_blender_file(filepath)
                    
                    if not any(house_objects.values()):
                        print(f"  Ignoré {filename}: aucun objet")
                        failed_files += 1
                        continue
                    
                    active_categories = [cat for cat, objs in house_objects.items() if objs]
                    if len(active_categories) < 2:
                        print(f"  Ignoré {filename}: moins de 2 classes")
                        failed_files += 1
                        continue
                    
                    points, labels = self.process_house(house_objects)
                    
                    if len(points) == 0 or len(labels) == 0:
                        print(f"  Ignoré {filename}: données vides")
                        failed_files += 1
                        continue
                    
                    unique_labels = np.unique(labels)
                    if len(unique_labels) < 2:
                        print(f"  Ignoré {filename}: une seule classe")
                        failed_files += 1
                        continue
                    
                    points_normalized = self.normalize_points(points)
                    
                    sample_data = {
                        'points': points_normalized.tolist(),
                        'labels': labels.tolist(),
                        'filename': filename,
                        'original_file': filepath,
                        'active_categories': active_categories,
                        'category_counts': {cat: len(objs) for cat, objs in house_objects.items() if objs}
                    }
                    
                    split_data.append(sample_data)
                    successful_files += 1
                    
                    unique_labels, counts = np.unique(labels, return_counts=True)
                    for label, count in zip(unique_labels, counts):
                        split_stats[int(label)] += int(count)
                        dataset_stats['label_distribution'][int(label)] += int(count)
                    
                    dataset_stats['total_samples'] += 1
                    dataset_stats['successful_files'] += 1
                    
                    print(f"  {filename} ({successful_files}/{len(files)}) - {len(active_categories)} classes")
                    
                except Exception as e:
                    print(f"  Erreur {filename}: {e}")
                    failed_files += 1
                    dataset_stats['failed_files'] += 1
                    continue
            
            # Sauvegarde du split
            if split_data:
                split_file = os.path.join(split_dir, f'{split_name}_data.pkl')
                with open(split_file, 'wb') as f:
                    pickle.dump(split_data, f)
                
                stats_file = os.path.join(split_dir, f'{split_name}_stats.json')
                with open(stats_file, 'w') as f:
                    split_stats_json = {int(k): int(v) for k, v in split_stats.items()}
                    json.dump(split_stats_json, f, indent=2)
                
                print(f"  Split '{split_name}': {len(split_data)} échantillons")
                print(f"     Réussis: {successful_files}, Échoués: {failed_files}")
            else:
                print(f"  Split '{split_name}' vide")
        
        # Métadonnées globales
        metadata = {
            'label_mapping': self.label_mapping,
            'label_colors': self.label_colors,
            'label_names': self.label_names,
            'num_points': int(self.num_points),
            'normalize': self.normalize,
            'dataset_stats': {
                'total_samples': int(dataset_stats['total_samples']),
                'points_per_sample': int(dataset_stats['points_per_sample']),
                'num_classes': int(dataset_stats['num_classes']),
                'successful_files': int(dataset_stats['successful_files']),
                'failed_files': int(dataset_stats['failed_files']),
                'label_distribution': {int(k): int(v) for k, v in dataset_stats['label_distribution'].items()}
            }
        }
        
        metadata_file = os.path.join(output_dir, 'dataset_metadata.json')
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        execution_time = time.time() - start_time
        
        print(f"\nDataset préparé!")
        print(f"Temps: {execution_time:.1f}s")
        print(f"Statistiques:")
        print(f"  Total échantillons: {dataset_stats['total_samples']}")
        print(f"  Points par échantillon: {dataset_stats['points_per_sample']}")
        print(f"  Fichiers réussis: {dataset_stats['successful_files']}")
        print(f"  Fichiers échoués: {dataset_stats['failed_files']}")
        
        if dataset_stats['label_distribution']:
            print(f"\nDistribution labels (4 classes):")
            total_points = sum(dataset_stats['label_distribution'].values())
            
            for label, count in sorted(dataset_stats['label_distribution'].items()):
                label_name = self.label_names.get(label, f"Unknown_{label}")
                percentage = (count / total_points) * 100 if total_points > 0 else 0
                print(f"  {label} - {label_name}: {count:,} points ({percentage:.1f}%)")
        
        if dataset_stats['successful_files'] > 0:
            speed = execution_time / dataset_stats['successful_files']
            print(f"\nVitesse: {speed:.1f}s par fichier")
        
        print(f"\nRépertoire sortie: {output_dir}")
        print("Fichiers créés:")
        
        for split_name in ['train', 'val', 'test']:
            split_dir = os.path.join(output_dir, split_name)
            data_file = os.path.join(split_dir, f'{split_name}_data.pkl')
            stats_file = os.path.join(split_dir, f'{split_name}_stats.json')
            
            if os.path.exists(data_file):
                data_size = os.path.getsize(data_file) / (1024 * 1024)
                print(f"  {split_name}/{split_name}_data.pkl ({data_size:.1f} MB)")
            if os.path.exists(stats_file):
                stats_size = os.path.getsize(stats_file) / 1024
                print(f"  {split_name}/{split_name}_stats.json ({stats_size:.1f} KB)")
        
        metadata_size = os.path.getsize(metadata_file) / 1024
        print(f"  dataset_metadata.json ({metadata_size:.1f} KB)")
        
        print(f"\nDataset prêt pour PointNet!")
        
        return metadata

def create_sample_analysis(output_dir):
    """
    Analyse d'un échantillon du dataset.
    """
    try:
        metadata_file = os.path.join(output_dir, 'dataset_metadata.json')
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        train_file = os.path.join(output_dir, 'train', 'train_data.pkl')
        if os.path.exists(train_file):
            with open(train_file, 'rb') as f:
                train_data = pickle.load(f)
            
            if train_data:
                sample = train_data[0]
                points = np.array(sample['points'])
                labels = np.array(sample['labels'])
                
                print(f"\nAnalyse échantillon: {sample['filename']}")
                print(f"   Points: {points.shape}")
                print(f"   Labels: {labels.shape}")
                print(f"   Classes: {sample['active_categories']}")
                
                unique_labels, counts = np.unique(labels, return_counts=True)
                print(f"   Distribution:")
                label_names = metadata['label_names']
                for label, count in zip(unique_labels, counts):
                    label_name = label_names[str(label)]
                    percentage = (count / len(labels)) * 100
                    print(f"     {label_name}: {count} points ({percentage:.1f}%)")
                
                print(f"   Coordonnées:")
                print(f"     X: [{points[:, 0].min():.3f}, {points[:, 0].max():.3f}]")
                print(f"     Y: [{points[:, 1].min():.3f}, {points[:, 1].max():.3f}]")
                print(f"     Z: [{points[:, 2].min():.3f}, {points[:, 2].max():.3f}]")
        
    except Exception as e:
        print(f"Erreur analyse: {e}")

def validate_dataset_integrity(output_dir):
    """
    Validation de l'intégrité du dataset.
    """
    print(f"\nValidation intégrité...")
    
    issues = []
    
    metadata_file = os.path.join(output_dir, 'dataset_metadata.json')
    if not os.path.exists(metadata_file):
        issues.append("Fichier metadata manquant")
        return issues
    
    with open(metadata_file, 'r') as f:
        metadata = json.load(f)
    
    for split_name in ['train', 'val', 'test']:
        split_dir = os.path.join(output_dir, split_name)
        data_file = os.path.join(split_dir, f'{split_name}_data.pkl')
        stats_file = os.path.join(split_dir, f'{split_name}_stats.json')
        
        if not os.path.exists(data_file):
            issues.append(f"Fichier {split_name}_data.pkl manquant")
            continue
        
        if not os.path.exists(stats_file):
            issues.append(f"Fichier {split_name}_stats.json manquant")
            continue
        
        try:
            with open(data_file, 'rb') as f:
                data = pickle.load(f)
            
            if not data:
                issues.append(f"Split {split_name} vide")
                continue
            
            sample = data[0]
            required_keys = ['points', 'labels', 'filename']
            for key in required_keys:
                if key not in sample:
                    issues.append(f"Clé {key} manquante dans {split_name}")
            
            points = np.array(sample['points'])
            labels = np.array(sample['labels'])
            
            expected_points = metadata['dataset_stats']['points_per_sample']
            if points.shape[0] != expected_points:
                issues.append(f"Nombre points incorrect {split_name}: {points.shape[0]} vs {expected_points}")
            
            if points.shape[1] != 3:
                issues.append(f"Dimension points incorrecte {split_name}: {points.shape[1]} vs 3")
            
            if len(labels) != expected_points:
                issues.append(f"Nombre labels incorrect {split_name}: {len(labels)} vs {expected_points}")
            
        except Exception as e:
            issues.append(f"Erreur lecture {split_name}: {e}")
    
    total_distribution = metadata['dataset_stats']['label_distribution']
    num_classes = len(total_distribution)
    
    if num_classes != 4:
        issues.append(f"Nombre classes incorrect: {num_classes} vs 4")
    
    expected_classes = set(range(4))
    actual_classes = set(int(k) for k in total_distribution.keys())
    missing_classes = expected_classes - actual_classes
    
    if missing_classes:
        issues.append(f"Classes manquantes: {missing_classes}")
    
    if not issues:
        print("Dataset validé!")
    else:
        print("Problèmes détectés:")
        for issue in issues:
            print(f"  - {issue}")
    
    return issues

def main():
    parser = argparse.ArgumentParser(
        description='Préparation des données PointNet pour maisons italiennes (5 classes)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples d'utilisation:
  python %(prog)s --input_dir ./italian_houses --output_dir ./dataset
  python %(prog)s --input_dir ./houses --output_dir ./data --num_points 4096
  python %(prog)s --input_dir ./houses --output_dir ./data --train_ratio 0.8 --val_ratio 0.1
        """
    )
    
    parser.add_argument('--input_dir', type=str, required=True,
                       help='Dossier contenant les fichiers .blend des maisons italiennes')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Dossier de sortie pour les données préparées')
    parser.add_argument('--num_points', type=int, default=2048,
                       help='Nombre de points par échantillon (défaut: 2048)')
    parser.add_argument('--normalize', action='store_true', default=True,
                       help='Normaliser les coordonnées des points (défaut: True)')
    parser.add_argument('--train_ratio', type=float, default=0.7,
                       help='Proportion pour l\'entraînement (défaut: 0.7)')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                       help='Proportion pour la validation (défaut: 0.15)')
    parser.add_argument('--analyze', action='store_true',
                       help='Effectuer une analyse détaillée après la préparation')
    parser.add_argument('--validate', action='store_true',
                       help='Valider l\'intégrité du dataset après création')
    
    args = parser.parse_args()
    
    # Initialisation du préparateur
    print(" Initialisation du préparateur PointNet...")
    preparator = PointNetDataPreparator(
        num_points=args.num_points,
        normalize=args.normalize
    )
    
    # Lancement de la préparation
    try:
        metadata = preparator.prepare_dataset(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio
        )
        
        # Analyse optionnelle
        if args.analyze:
            create_sample_analysis(args.output_dir)
        
        # Validation optionnelle
        if args.validate:
            validate_dataset_integrity(args.output_dir)
        
        print(f"\n Préparation terminée avec succès!")
        print(f" Dataset disponible dans: {args.output_dir}")
        
    except KeyboardInterrupt:
        print(f"\n Préparation interrompue par l'utilisateur")
    except Exception as e:
        print(f"\n Erreur lors de la préparation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()