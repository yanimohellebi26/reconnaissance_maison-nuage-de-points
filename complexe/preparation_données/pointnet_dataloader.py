import torch
import torch.utils.data as data
import numpy as np
import pickle
import json
import os
from torch.utils.data import DataLoader
import random

class ItalianArchitecturalDataset(data.Dataset):    
    def __init__(self, data_dir, split='train', augment=True, 
                 rotation_range=15, noise_std=0.01, jitter_std=0.01):
        """
        Dataset pour les maisons italiennes avec 4 classes de segmentation.
        """
        self.data_dir = data_dir
        self.split = split
        self.augment = augment and (split == 'train')
        self.rotation_range = rotation_range
        self.noise_std = noise_std
        self.jitter_std = jitter_std
        
        # Chargement des métadonnées
        metadata_file = os.path.join(data_dir, 'dataset_metadata.json')
        if not os.path.exists(metadata_file):
            raise FileNotFoundError(f"Fichier metadata manquant: {metadata_file}")
            
        with open(metadata_file, 'r') as f:
            self.metadata = json.load(f)
        
        # Classes italiennes
        expected_classes = {
           'walls': 0,
           'roof': 1,
           'doors': 2,
           'windows': 3
        }
        
        self.label_mapping = self.metadata['label_mapping']
        if self.label_mapping != expected_classes:
            print("Attention: Label mapping différent")
            print(f"Trouvé: {self.label_mapping}")
            print(f"Attendu: {expected_classes}")
        
        self.num_classes = self.metadata['dataset_stats']['num_classes']
        self.num_points = self.metadata['dataset_stats']['points_per_sample']
        self.label_names = {
            0: "walls",
            1: "roof",
            2: "doors",
            3: "windows"
        }
        self.label_colors = self.metadata.get('label_colors', {})
        
        # Chargement des données du split
        split_file = os.path.join(data_dir, split, f'{split}_data.pkl')
        if not os.path.exists(split_file):
            raise FileNotFoundError(f"Fichier données manquant: {split_file}")
            
        with open(split_file, 'rb') as f:
            self.data = pickle.load(f)
        
        if not self.data:
            raise ValueError(f"Dataset {split} vide")
        
        print(f"Dataset italien {split} chargé:")
        print(f"  {len(self.data)} échantillons")
        print(f"  {self.num_points} points par échantillon") 
        print(f"  {self.num_classes} classes")
        if self.augment:
            print(f"  Augmentations activées")
        
        self._validate_data()
        self.class_weights = self._calculate_class_weights()
        
    def _validate_data(self):
        """
        Valide la cohérence des données chargées.
        """
        print("Validation données...")
        
        sample = self.data[0]
        required_keys = ['points', 'labels', 'filename']
        
        for key in required_keys:
            if key not in sample:
                raise KeyError(f"Clé manquante: {key}")
        
        points = np.array(sample['points'])
        labels = np.array(sample['labels'])
        
        if points.shape[0] != self.num_points:
            raise ValueError(f"Nombre points incorrect: {points.shape[0]} vs {self.num_points}")
        
        if points.shape[1] != 3:
            raise ValueError(f"Dimension points incorrecte: {points.shape[1]} vs 3")
        
        if len(labels) != self.num_points:
            raise ValueError(f"Nombre labels incorrect: {len(labels)} vs {self.num_points}")
        
        unique_labels = np.unique(labels)
        if np.max(unique_labels) >= self.num_classes:
            raise ValueError(f"Label invalide: {np.max(unique_labels)} >= {self.num_classes}")
        
        if np.min(unique_labels) < 0:
            raise ValueError(f"Label négatif: {np.min(unique_labels)}")
        
        print("Validation réussie")
        
    def _calculate_class_weights(self):
        """
        Calcule les poids de classe pour gérer le déséquilibre.
        """
        print("Calcul poids de classe...")
        
        class_counts = np.zeros(self.num_classes)
        
        for sample in self.data:
            labels = np.array(sample['labels'])
            unique_labels, counts = np.unique(labels, return_counts=True)
            for label, count in zip(unique_labels, counts):
                class_counts[int(label)] += count
        
        total_samples = np.sum(class_counts)
        
        class_weights = np.where(class_counts > 0, 
                                total_samples / (self.num_classes * class_counts),
                                1.0)
        
        class_weights = class_weights / np.sum(class_weights) * self.num_classes
        
        print("Poids de classe:")
        for i, weight in enumerate(class_weights):
            label_name = self.label_names.get(i, f"Class_{i}")
            count = int(class_counts[i])
            percentage = (count / total_samples) * 100 if total_samples > 0 else 0
            print(f"  {label_name}: {weight:.3f} (count: {count:,}, {percentage:.1f}%)")
        
        return torch.FloatTensor(class_weights)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        """
        Récupère un échantillon du dataset.
        """
        sample = self.data[idx]
        
        points = np.array(sample['points'], dtype=np.float32)
        labels = np.array(sample['labels'], dtype=np.int64)
        
        if self.augment:
            points = self._augment_point_cloud(points)
        
        points = torch.from_numpy(points)
        labels = torch.from_numpy(labels)
        
        assert points.shape == (self.num_points, 3), f"Dimension incorrecte: {points.shape}"
        assert labels.shape == (self.num_points,), f"Dimension labels incorrecte: {labels.shape}"
        
        return points, labels
    
    def _augment_point_cloud(self, points):
        """
        Applique les augmentations de données adaptées aux maisons italiennes.
        """
        # Rotation aléatoire autour de Z (vertical)
        if random.random() < 0.8:
            angle = np.random.uniform(-self.rotation_range, self.rotation_range)
            angle_rad = np.deg2rad(angle)
            
            cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
            rotation_matrix = np.array([
                [cos_a, -sin_a, 0],
                [sin_a, cos_a, 0],
                [0, 0, 1]
            ], dtype=np.float32)
            
            points = points @ rotation_matrix.T
        
        # Flip horizontal aléatoire
        if random.random() < 0.4:
            if random.random() < 0.5:
                points[:, 0] = -points[:, 0]
            else:
                points[:, 1] = -points[:, 1]
        
        # Mise à l'échelle uniforme
        if random.random() < 0.6:
            scale_factor = np.random.uniform(0.95, 1.05)
            points = points * scale_factor
        
        # Translation aléatoire
        if random.random() < 0.3:
            translation = np.random.normal(0, 0.02, 3).astype(np.float32)
            points = points + translation
        
        # Bruit gaussien
        if random.random() < 0.7:
            noise = np.random.normal(0, self.noise_std, points.shape).astype(np.float32)
            points = points + noise
        
        # Jittering
        if random.random() < 0.5:
            jitter = np.random.normal(0, self.jitter_std, points.shape).astype(np.float32)
            points = points + jitter
        
        # Dropout de points
        if random.random() < 0.25:
            dropout_ratio = np.random.uniform(0.02, 0.08)
            num_keep = int(len(points) * (1 - dropout_ratio))
            keep_indices = np.random.choice(len(points), num_keep, replace=False)
            
            duplicate_indices = np.random.choice(keep_indices, 
                                               len(points) - num_keep, replace=True)
            all_indices = np.concatenate([keep_indices, duplicate_indices])
            np.random.shuffle(all_indices)
            points = points[all_indices]
        
        return points.astype(np.float32)
    
    def get_class_weights(self):
        """Retourne les poids de classe pour la loss function."""
        return self.class_weights
    
    def get_sample_info(self, idx):
        """
        Retourne les informations détaillées sur un échantillon.
        """
        if idx >= len(self.data):
            raise IndexError(f"Index {idx} hors limites (dataset size: {len(self.data)})")
            
        sample = self.data[idx]
        
        labels = np.array(sample['labels'])
        unique_labels, counts = np.unique(labels, return_counts=True)
        
        label_stats = {}
        
        for label, count in zip(unique_labels, counts):
            label_name = self.label_names.get(int(label), f"Class_{label}")
            percentage = (count / len(labels)) * 100
            label_stats[label_name] = {
                'label_id': int(label),
                'count': int(count),
                'percentage': round(percentage, 2)
            }
        
        points = np.array(sample['points'])
        bbox_min = points.min(axis=0)
        bbox_max = points.max(axis=0)
        bbox_size = bbox_max - bbox_min
        
        return {
            'filename': sample['filename'],
            'original_file': sample.get('original_file', 'Unknown'),
            'num_points': len(sample['points']),
            'label_distribution': label_stats,
            'active_categories': sample.get('active_categories', list(label_stats.keys())),
            'category_counts': sample.get('category_counts', {}),
            'bounding_box': {
                'min': bbox_min.tolist(),
                'max': bbox_max.tolist(),
                'size': bbox_size.tolist(),
                'center': ((bbox_min + bbox_max) / 2).tolist()
            }
        }
    
    def get_dataset_statistics(self):
        """
        Calcule les statistiques complètes du dataset.
        """
        print("Calcul statistiques dataset...")
        
        all_class_counts = np.zeros(self.num_classes)
        all_bbox_sizes = []
        files_by_type = {}
        
        for sample in self.data:
            labels = np.array(sample['labels'])
            unique_labels, counts = np.unique(labels, return_counts=True)
            for label, count in zip(unique_labels, counts):
                all_class_counts[int(label)] += count
            
            points = np.array(sample['points'])
            bbox_size = points.max(axis=0) - points.min(axis=0)
            all_bbox_sizes.append(bbox_size)
            
            filename = sample['filename']
            if 'villa' in filename:
                file_type = 'villa'
            elif 'townhouse' in filename:
                file_type = 'townhouse'
            elif 'farmhouse' in filename:
                file_type = 'farmhouse'
            elif 'palazzo' in filename:
                file_type = 'palazzo'
            else:
                file_type = 'unknown'
            
            files_by_type[file_type] = files_by_type.get(file_type, 0) + 1
        
        all_bbox_sizes = np.array(all_bbox_sizes)
        total_points = np.sum(all_class_counts)
        
        stats = {
            'num_samples': len(self.data),
            'num_points_per_sample': self.num_points,
            'num_classes': self.num_classes,
            'class_distribution': {
                self.label_names.get(i, f"Class_{i}"): {
                    'count': int(all_class_counts[i]),
                    'percentage': (all_class_counts[i] / total_points) * 100 if total_points > 0 else 0
                }
                for i in range(self.num_classes)
            },
            'bbox_statistics': {
                'mean_size': all_bbox_sizes.mean(axis=0).tolist(),
                'std_size': all_bbox_sizes.std(axis=0).tolist(),
                'min_size': all_bbox_sizes.min(axis=0).tolist(),
                'max_size': all_bbox_sizes.max(axis=0).tolist()
            },
            'file_types': files_by_type
        }
        
        return stats


class ItalianPointCloudVisualization:    
    @staticmethod
    def visualize_sample(dataset, idx, save_path=None, show_stats=True):
        """
        Visualise un échantillon du dataset avec les couleurs italiennes.
        """
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D
        except ImportError:
            print("Matplotlib requis pour visualisation")
            return
        
        points, labels = dataset[idx]
        points = points.numpy()
        labels = labels.numpy()
        
        info = dataset.get_sample_info(idx)
        
        fig = plt.figure(figsize=(16, 12))
        fig.suptitle(f'Maison Italienne - {info["filename"]}', fontsize=16, fontweight='bold')
        
        italian_colors = {
           0: '#CC9966',  # Beige pour murs
           1: '#B33A1A',  # Rouge tuile pour toit
           2: '#4D3319',  # Brun foncé pour portes
           3: '#7FB3D3'   # Bleu clair pour fenêtres
        }
        
        # Vue 3D principale
        ax1 = fig.add_subplot(221, projection='3d')
        
        for label_val in np.unique(labels):
            mask = labels == label_val
            if np.any(mask):
                label_name = dataset.label_names.get(int(label_val), f"Class_{label_val}")
                color = italian_colors.get(int(label_val), '#808080')
                
                ax1.scatter(points[mask, 0], points[mask, 1], points[mask, 2],
                           c=color, label=label_name, s=2, alpha=0.8)
        
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.set_title('Vue 3D - Architecture Italienne')
        ax1.legend(loc='upper left', fontsize=8)
        
        # Vue de dessus
        ax2 = fig.add_subplot(222)
        for label_val in np.unique(labels):
            mask = labels == label_val
            if np.any(mask):
                label_name = dataset.label_names.get(int(label_val), f"Class_{label_val}")
                color = italian_colors.get(int(label_val), '#808080')
                ax2.scatter(points[mask, 0], points[mask, 1], 
                           c=color, label=label_name, s=2, alpha=0.8)
        
        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_title('Plan architectural')
        ax2.axis('equal')
        ax2.grid(True, alpha=0.3)
        
        # Vue de face
        ax3 = fig.add_subplot(223)
        for label_val in np.unique(labels):
            mask = labels == label_val
            if np.any(mask):
                color = italian_colors.get(int(label_val), '#808080')
                ax3.scatter(points[mask, 0], points[mask, 2], 
                           c=color, s=2, alpha=0.8)
        
        ax3.set_xlabel('X (m)')
        ax3.set_ylabel('Z (m)')
        ax3.set_title('Élévation')
        ax3.axis('equal')
        ax3.grid(True, alpha=0.3)
        
        # Statistiques
        if show_stats:
            ax4 = fig.add_subplot(224)
            ax4.axis('off')
            
            stats_text = f"Fichier: {info['filename']}\n"
            stats_text += f"Points: {info['num_points']:,}\n"
            stats_text += f"Type: {info.get('active_categories', [])}\n\n"
            
            stats_text += "Distribution classes:\n"
            for class_name, stats in info['label_distribution'].items():
                stats_text += f"  {class_name}: {stats['count']:,} ({stats['percentage']:.1f}%)\n"
            
            bbox = info['bounding_box']
            stats_text += f"\nDimensions (m):\n"
            stats_text += f"  Largeur: {bbox['size'][0]:.2f}\n"
            stats_text += f"  Profondeur: {bbox['size'][1]:.2f}\n"
            stats_text += f"  Hauteur: {bbox['size'][2]:.2f}\n"
            
            ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes, 
                    fontsize=10, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualisation sauvegardée: {save_path}")
        else:
            plt.show()
        
        plt.close()

    @staticmethod
    def plot_class_distribution(dataset, save_path=None):
        """
        Graphique de la distribution des classes.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("Matplotlib requis pour visualisation")
            return
        
        stats = dataset.get_dataset_statistics()
        
        class_names = []
        class_counts = []
        
        italian_colors = ['#CC9966', '#B33A1A', '#4D3319', '#7FB3D3']
        
        for class_name, data in stats['class_distribution'].items():
            class_names.append(class_name.replace('_', '\n'))
            class_counts.append(data['count'])
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Barres
        bars = ax1.bar(class_names, class_counts, color=italian_colors[:len(class_names)], alpha=0.8)
        ax1.set_ylabel('Nombre de points')
        ax1.set_title('Distribution Classes - Architecture Italienne')
        ax1.tick_params(axis='x', rotation=45)
        
        for bar, count in zip(bars, class_counts):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + max(class_counts)*0.01,
                    f'{count:,}', ha='center', va='bottom', fontsize=9)
        
        # Secteurs
        percentages = [data['percentage'] for data in stats['class_distribution'].values()]
        ax2.pie(percentages, labels=class_names, colors=italian_colors[:len(class_names)], 
                autopct='%1.1f%%', startangle=90)
        ax2.set_title('Répartition Proportionnelle')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Graphique sauvegardé: {save_path}")
        else:
            plt.show()
        
        plt.close()


def create_dataloaders(data_dir, batch_size=16, num_workers=4, augment_train=True):
    """
    Crée les DataLoaders pour l'entraînement PointNet sur les maisons italiennes.
    """
    print("Création DataLoaders maisons italiennes...")
    
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Répertoire données introuvable: {data_dir}")
    
    train_dataset = ItalianArchitecturalDataset(
        data_dir, split='train', augment=augment_train
    )
    
    val_dataset = ItalianArchitecturalDataset(
        data_dir, split='val', augment=False
    )
    
    test_dataset = ItalianArchitecturalDataset(
        data_dir, split='test', augment=False
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        persistent_workers=num_workers > 0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=num_workers > 0
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=num_workers > 0
    )
    
    dataset_info = {
        'num_classes': train_dataset.num_classes,
        'num_points': train_dataset.num_points,
        'class_weights': train_dataset.get_class_weights(),
        'label_mapping': train_dataset.label_mapping,
        'label_names': train_dataset.label_names,
        'label_colors': train_dataset.label_colors,
        'train_size': len(train_dataset),
        'val_size': len(val_dataset),
        'test_size': len(test_dataset),
        'total_size': len(train_dataset) + len(val_dataset) + len(test_dataset)
    }
    
    print(f"DataLoaders créés:")
    print(f"  Train: {len(train_loader)} batches ({dataset_info['train_size']} échantillons)")
    print(f"  Val: {len(val_loader)} batches ({dataset_info['val_size']} échantillons)")
    print(f"  Test: {len(test_loader)} batches ({dataset_info['test_size']} échantillons)")
    print(f"  Batch size: {batch_size}")
    print(f"  Classes: {dataset_info['num_classes']} (architecture italienne)")
    print(f"  GPU optimisé: {torch.cuda.is_available()}")
    
    return train_loader, val_loader, test_loader, dataset_info


def test_dataloader(data_dir, visualize_samples=3, show_distribution=True):
    """
    Teste le chargement des données et visualise les maisons italiennes.
    """
    print("Test DataLoader maisons italiennes...")
    
    try:
        train_loader, val_loader, test_loader, dataset_info = create_dataloaders(
            data_dir, batch_size=4, num_workers=0
        )
        
        print("\nTest chargement batch...")
        train_iter = iter(train_loader)
        batch_points, batch_labels = next(train_iter)
        
        print(f"  Points shape: {batch_points.shape}")
        print(f"  Labels shape: {batch_labels.shape}")
        print(f"  Types: {batch_points.dtype}, {batch_labels.dtype}")
        print(f"  Plage coordonnées: [{batch_points.min():.3f}, {batch_points.max():.3f}]")
        print(f"  Labels présents: {torch.unique(batch_labels).tolist()}")
        
        assert batch_points.shape[1] == dataset_info['num_points'], \
            f"Nombre points incorrect: {batch_points.shape[1]} vs {dataset_info['num_points']}"
        assert batch_points.shape[2] == 3, \
            f"Dimensions incorrectes: {batch_points.shape[2]} vs 3"
        assert batch_labels.max() < dataset_info['num_classes'], \
            f"Label invalide: {batch_labels.max()} >= {dataset_info['num_classes']}"
        
        print("Tests cohérence réussis")
        
        train_dataset = train_loader.dataset
        stats = train_dataset.get_dataset_statistics()
        print(f"\nStatistiques dataset:")
        print(f"  Types maisons: {stats['file_types']}")
        for class_name, data in stats['class_distribution'].items():
            print(f"  {class_name}: {data['count']:,} points ({data['percentage']:.1f}%)")
        
        if show_distribution:
            try:
                ItalianPointCloudVisualization.plot_class_distribution(train_dataset)
            except Exception as e:
                print(f"Visualisation distribution échouée: {e}")
        
        if visualize_samples > 0:
            print(f"\nVisualisation {visualize_samples} échantillons...")
            
            for i in range(min(visualize_samples, len(train_dataset))):
                print(f"\nÉchantillon {i+1}:")
                info = train_dataset.get_sample_info(i)
                print(f"  Fichier: {info['filename']}")
                print(f"  Catégories: {info['active_categories']}")
                print(f"  Dimensions: {info['bounding_box']['size']}")
                print(f"  Distribution classes:")
                for class_name, stats in info['label_distribution'].items():
                    print(f"    {class_name}: {stats['count']} points ({stats['percentage']:.1f}%)")
                
                try:
                    ItalianPointCloudVisualization.visualize_sample(train_dataset, i)
                except Exception as e:
                    print(f"  Visualisation 3D échouée: {e}")
        
        # Test augmentations
        print(f"\nTest augmentations...")
        sample_idx = 0
        original_points, original_labels = train_dataset.data[sample_idx]['points'], train_dataset.data[sample_idx]['labels']
        
        train_dataset.augment = False
        points_no_aug, labels_no_aug = train_dataset[sample_idx]
        
        train_dataset.augment = True
        points_aug, labels_aug = train_dataset[sample_idx]
        
        print(f"  Points originaux: {np.array(original_points).shape}")
        print(f"  Points sans augmentation: {points_no_aug.shape}")
        print(f"  Points avec augmentation: {points_aug.shape}")
        print(f"  Différence moyenne: {torch.mean(torch.abs(points_no_aug - points_aug)):.6f}")
        print(f"  Labels identiques: {torch.equal(labels_no_aug, labels_aug)}")
        
        print(f"\nTest DataLoader terminé!")
        print(f"Dataset prêt pour PointNet!")
        
        return train_loader, val_loader, test_loader, dataset_info
        
    except Exception as e:
        print(f"Erreur test: {e}")
        import traceback
        traceback.print_exc()
        raise

def analyze_dataset_balance(data_dir):
    """
    Analyse l'équilibre du dataset et suggère des améliorations.
    """
    
    try:
        # Chargement du dataset de train
        train_dataset = ItalianArchitecturalDataset(data_dir, split='train', augment=False)
        stats = train_dataset.get_dataset_statistics()
        
        # Analyse de l'équilibre des classes
        class_percentages = [data['percentage'] for data in stats['class_distribution'].values()]
        class_names = list(stats['class_distribution'].keys())
        
        # Calcul des métriques d'équilibre
        mean_percentage = np.mean(class_percentages)
        std_percentage = np.std(class_percentages)
        min_percentage = np.min(class_percentages)
        max_percentage = np.max(class_percentages)
        
        imbalance_ratio = max_percentage / min_percentage if min_percentage > 0 else float('inf')
        
        print(f"\n Métriques d'équilibre:")
        print(f" Pourcentage moyen: {mean_percentage:.1f}%")
        print(f" Écart-type: {std_percentage:.1f}%")
        print(f" Classe minoritaire: {min_percentage:.1f}% ({class_names[np.argmin(class_percentages)]})")
        print(f" Classe majoritaire: {max_percentage:.1f}% ({class_names[np.argmax(class_percentages)]})")
        print(f" Ratio de déséquilibre: {imbalance_ratio:.2f}")
        
        # Recommandations
        print(f"\n Recommandations:")
        if imbalance_ratio > 5:
            print(f"  Déséquilibre significatif détecté!")
            print(f"  Utilisez les class_weights dans la loss function")
            print(f"  Considérez l'augmentation de données ciblée")
        elif imbalance_ratio > 2:
            print(f"  ℹLéger déséquilibre détecté")
            print(f"  Les class_weights sont recommandés")
        else:
            print(f"  Dataset bien équilibré!")
        
        # Poids recommandés
        weights = train_dataset.get_class_weights()
        print(f"\nPoids recommandés pour la loss function:")
        for i, (class_name, weight) in enumerate(zip(class_names, weights)):
            print(f"  {class_name}: {weight:.3f}")
        
        return {
            'imbalance_ratio': imbalance_ratio,
            'class_weights': weights,
            'recommendations': {
                'use_class_weights': imbalance_ratio > 2,
                'targeted_augmentation': imbalance_ratio > 5
            }
        }
        
    except Exception as e:
        print(f" Erreur lors de l'analyse: {e}")
        return None


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='DataLoader pour maisons italiennes PointNet',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples d'utilisation:
  python %(prog)s --data_dir ./dataset --test
  python %(prog)s --data_dir ./dataset --visualize 5 --analyze
  python %(prog)s --data_dir ./dataset --batch_size 32 --test
        """
    )
    
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Répertoire contenant les données préparées')
    parser.add_argument('--test', action='store_true',
                       help='Exécuter les tests du DataLoader')
    parser.add_argument('--visualize', type=int, default=0,
                       help='Nombre d\'échantillons à visualiser (0 = aucun)')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Taille des batches pour les tests')
    parser.add_argument('--analyze', action='store_true',
                       help='Analyser l\'équilibre du dataset')
    parser.add_argument('--no_distribution', action='store_true',
                       help='Ne pas afficher le graphique de distribution')
    
    args = parser.parse_args()
    
    # Vérification que le répertoire existe
    if not os.path.exists(args.data_dir):
        print(f" Erreur: répertoire introuvable '{args.data_dir}'")
        exit(1)
    
    try:
        if args.test:
            # Test complet du DataLoader
            test_dataloader(
                args.data_dir, 
                visualize_samples=args.visualize,
                show_distribution=not args.no_distribution
            )
        else:
            # Création simple des DataLoaders
            train_loader, val_loader, test_loader, dataset_info = create_dataloaders(
                args.data_dir, 
                batch_size=args.batch_size
            )
            print(f" DataLoaders créés avec succès!")
        
        if args.analyze:
            # Analyse de l'équilibre
            analyze_dataset_balance(args.data_dir)
            
    except KeyboardInterrupt:
        print(f"\n Test interrompu par l'utilisateur")
    except Exception as e:
        print(f" Erreur: {e}")
        import traceback
        traceback.print_exc()