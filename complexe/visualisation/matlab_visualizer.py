import torch
import numpy as np
import os
import scipy.io as sio
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import argparse
from tqdm import tqdm
import json
import sys
import importlib.util
import glob

def import_from_path(module_name, file_path):
    """Import un module depuis un chemin spécifique."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def find_files_recursively(base_dir, filename):
    """Trouve un fichier récursivement dans l'arborescence."""
    search_pattern = os.path.join(base_dir, '**', filename)
    matches = glob.glob(search_pattern, recursive=True)
    return matches

class PointNetMatlabVisualizer:
    """
    Visualiseur pour exporter les prédictions PointNet vers MATLAB.
    Génère des nuages de points colorés par classe prédite.
    """
    
    def __init__(self, model_path, data_dir):
        self.model_path = model_path
        self.data_dir = data_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Recherche intelligente des fichiers du projet
        self.project_root = self.find_project_root()
        
        # Couleurs pour les 4 classes italiennes (format RGB 0-1)
        self.class_colors = {
            0: [0.85, 0.8, 0.7],   # Beige pour walls
            1: [0.7, 0.25, 0.15],  # Rouge tuile pour roof
            2: [0.3, 0.2, 0.1],    # Brun foncé pour doors
            3: [0.5, 0.7, 0.9]     # Bleu clair pour windows
        }
        
        # Noms des classes
        self.class_names = {
            0: "walls",
            1: "roof", 
            2: "doors",
            3: "windows"
        }
        
        # Chargement du modèle et des données
        self.load_model()
        self.load_data()
    
    def find_project_root(self):
        """Trouve la racine du projet en remontant l'arborescence."""
        current = os.path.dirname(os.path.abspath(__file__))
        
        max_levels = 5
        for _ in range(max_levels):
            pointnet_files = find_files_recursively(current, 'pointnet_*.py')
            entrainement_dir = os.path.join(current, 'entrainement')
            
            if pointnet_files or os.path.exists(entrainement_dir):
                return current
            
            parent = os.path.dirname(current)
            if parent == current:
                break
            current = parent
        
        return os.path.dirname(os.path.dirname(self.data_dir))
    
    def load_model(self):
        """Charge le modèle PointNet depuis le checkpoint."""
        print(f"Chargement modèle...")
        
        # Recherche de pointent.py
        pointnet_files = find_files_recursively(self.project_root, 'pointent.py')
        
        if not pointnet_files:
            possible_paths = [
                os.path.join(self.project_root, 'entrainement', 'pointent.py'),
                os.path.join(os.path.dirname(self.project_root), 'entrainement', 'pointent.py'),
                os.path.join(self.project_root, '..', 'entrainement', 'pointent.py')
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    pointnet_files = [path]
                    break
        
        if not pointnet_files:
            raise FileNotFoundError(f"pointent.py non trouvé")
        
        # Import dynamique
        try:
            pointnet_module = import_from_path('pointent', pointnet_files[0])
            PointNetSegmentation = pointnet_module.PointNetSegmentation
            TrainingConfig = pointnet_module.TrainingConfig
        except Exception as e:
            raise ImportError(f"Erreur import pointent.py: {e}")
        
        # Chargement du checkpoint
        try:
            checkpoint = torch.load(self.model_path, map_location=self.device)
        except Exception as e:
            raise FileNotFoundError(f"Erreur chargement modèle: {e}")
        
        # Configuration du modèle
        config_dict = checkpoint['config']
        self.config = TrainingConfig()
        for key, value in config_dict.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
        
        # Création et chargement du modèle
        self.model = PointNetSegmentation(
            num_classes=self.config.num_classes,
            num_points=self.config.num_points,
            dropout=self.config.dropout
        )
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Modèle chargé - {self.config.num_classes} classes, {self.config.num_points} points")
    
    def load_data(self):
        """Charge les données de test."""
        print(f"Chargement données...")
        
        # Recherche du dataloader
        dataloader_files = find_files_recursively(self.project_root, 'pointnet_dataloader.py')
        
        if not dataloader_files:
            possible_paths = [
                os.path.join(self.project_root, 'preparation_données', 'pointnet_dataloader.py'),
                os.path.join(self.project_root, 'pointnet_dataloader.py'),
                os.path.join(os.path.dirname(self.project_root), 'pointnet_dataloader.py')
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    dataloader_files = [path]
                    break
        
        if not dataloader_files:
            raise FileNotFoundError(f"pointnet_dataloader.py non trouvé")
        
        try:
            # Import du module
            dataloader_module = import_from_path('pointnet_dataloader', dataloader_files[0])
            
            # Création du DataLoader (supprime les prints du dataloader)
            import warnings
            warnings.filterwarnings('ignore')
            
            _, _, self.test_loader, self.dataset_info = dataloader_module.create_dataloaders(
                self.data_dir, batch_size=1, num_workers=0
            )
            
            print(f"Données chargées - {self.dataset_info['test_size']} échantillons test")
            
        except Exception as e:
            raise Exception(f"Erreur chargement données: {e}")
    
    def predict_sample(self, points):
        """Effectue une prédiction sur un échantillon."""
        with torch.no_grad():
            points = points.to(self.device)
            pred, _, _ = self.model(points)
            pred_labels = pred.argmax(dim=1)  # (batch_size, num_points)
            
            # Récupération des probabilités pour analyse
            probabilities = torch.softmax(pred, dim=1)  # (batch_size, num_classes, num_points)
            
            return pred_labels.cpu().numpy(), probabilities.cpu().numpy()
    
    def visualize_sample_python(self, points, true_labels, pred_labels, sample_idx, save_dir):
        """Crée une visualisation Python avant export MATLAB."""
        fig = plt.figure(figsize=(20, 6))
        
        # Vue 1: Labels vrais
        ax1 = fig.add_subplot(131, projection='3d')
        for class_id in range(4):
            mask = true_labels == class_id
            if np.any(mask):
                color = self.class_colors[class_id]
                ax1.scatter(points[mask, 0], points[mask, 1], points[mask, 2], 
                           c=[color], s=1, alpha=0.8, label=self.class_names[class_id])
        
        ax1.set_title(f'Labels Vrais - Échantillon {sample_idx}')
        ax1.legend()
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        
        # Vue 2: Prédictions
        ax2 = fig.add_subplot(132, projection='3d')
        for class_id in range(4):
            mask = pred_labels == class_id
            if np.any(mask):
                color = self.class_colors[class_id]
                ax2.scatter(points[mask, 0], points[mask, 1], points[mask, 2], 
                           c=[color], s=1, alpha=0.8, label=self.class_names[class_id])
        
        ax2.set_title(f'Prédictions - Échantillon {sample_idx}')
        ax2.legend()
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_zlabel('Z')
        
        # Vue 3: Erreurs
        ax3 = fig.add_subplot(133, projection='3d')
        correct_mask = (true_labels == pred_labels)
        error_mask = ~correct_mask
        
        # Points corrects en vert
        if np.any(correct_mask):
            ax3.scatter(points[correct_mask, 0], points[correct_mask, 1], points[correct_mask, 2], 
                       c='green', s=1, alpha=0.6, label='Correct')
        
        # Points incorrects en rouge
        if np.any(error_mask):
            ax3.scatter(points[error_mask, 0], points[error_mask, 1], points[error_mask, 2], 
                       c='red', s=1, alpha=0.8, label='Erreur')
        
        ax3.set_title(f'Analyse des Erreurs - Échantillon {sample_idx}')
        ax3.legend()
        ax3.set_xlabel('X')
        ax3.set_ylabel('Y')
        ax3.set_zlabel('Z')
        
        plt.tight_layout()
        
        # Sauvegarde
        preview_path = os.path.join(save_dir, f'preview_sample_{sample_idx:03d}.png')
        plt.savefig(preview_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return preview_path
    
    def export_to_matlab(self, points, true_labels, pred_labels, probabilities, 
                        sample_idx, accuracy, save_dir):
        """Exporte les données vers un format MATLAB."""
        
        # Préparation des données pour MATLAB
        matlab_data = {
            # Données de base
            'points': points.astype(np.float64),
            'true_labels': true_labels.astype(np.int32),
            'pred_labels': pred_labels.astype(np.int32),
            'probabilities': probabilities.astype(np.float64),
            
            # Métadonnées
            'sample_id': sample_idx,
            'accuracy': accuracy,
            'num_points': len(points),
            'num_classes': 4,
            
            # Couleurs pour MATLAB (format RGB 0-255)
            'class_colors': np.array([
                [217, 204, 178],  # Beige pour walls
                [179, 64, 38],    # Rouge tuile pour roof  
                [77, 51, 26],     # Brun foncé pour doors
                [128, 179, 230]   # Bleu clair pour windows
            ], dtype=np.uint8),
            
            # Noms des classes
            'class_names': ['walls', 'roof', 'doors', 'windows'],
            
            # Statistiques par classe
            'class_stats': {}
        }
        
        # Calcul des statistiques par classe
        for class_id in range(4):
            true_mask = (true_labels == class_id)
            pred_mask = (pred_labels == class_id)
            
            true_count = np.sum(true_mask)
            pred_count = np.sum(pred_mask)
            correct_count = np.sum(true_mask & pred_mask)
            
            precision = correct_count / pred_count if pred_count > 0 else 0
            recall = correct_count / true_count if true_count > 0 else 0
            
            matlab_data['class_stats'][f'class_{class_id}'] = {
                'name': self.class_names[class_id],
                'true_count': int(true_count),
                'pred_count': int(pred_count),
                'correct_count': int(correct_count),
                'precision': float(precision),
                'recall': float(recall)
            }
        
        # Sauvegarde au format .mat
        mat_path = os.path.join(save_dir, f'pointnet_result_{sample_idx:03d}.mat')
        sio.savemat(mat_path, matlab_data)
        
        return mat_path
    
    def create_matlab_script(self, save_dir):
        """Crée un script MATLAB pour visualiser les résultats."""
        matlab_script = """
function visualize_pointnet_results(mat_file)
% VISUALIZE_POINTNET_RESULTS - Visualise les résultats PointNet
% Usage: visualize_pointnet_results('pointnet_result_001.mat')

    % Chargement des données
    data = load(mat_file);
    points = data.points;
    true_labels = data.true_labels + 1;  % MATLAB indexing starts at 1
    pred_labels = data.pred_labels + 1;
    class_colors = data.class_colors / 255;  % Normalisation RGB
    class_names = data.class_names;
    
    % Création de la figure
    figure('Position', [100, 100, 1500, 500]);
    
    % Subplot 1: Labels vrais
    subplot(1, 3, 1);
    hold on;
    for i = 1:4
        mask = (true_labels == i);
        if sum(mask) > 0
            scatter3(points(mask, 1), points(mask, 2), points(mask, 3), ...
                    2, class_colors(i, :), 'filled', 'MarkerFaceAlpha', 0.8);
        end
    end
    title(sprintf('Labels Vrais - Échantillon %d', data.sample_id));
    xlabel('X'); ylabel('Y'); zlabel('Z');
    legend(class_names, 'Location', 'best');
    axis equal; grid on;
    view(45, 30);
    
    % Subplot 2: Prédictions
    subplot(1, 3, 2);
    hold on;
    for i = 1:4
        mask = (pred_labels == i);
        if sum(mask) > 0
            scatter3(points(mask, 1), points(mask, 2), points(mask, 3), ...
                    2, class_colors(i, :), 'filled', 'MarkerFaceAlpha', 0.8);
        end
    end
    title(sprintf('Prédictions - Accuracy: %.2f%%', data.accuracy * 100));
    xlabel('X'); ylabel('Y'); zlabel('Z');
    legend(class_names, 'Location', 'best');
    axis equal; grid on;
    view(45, 30);
    
    % Subplot 3: Analyse des erreurs
    subplot(1, 3, 3);
    hold on;
    correct_mask = (true_labels == pred_labels);
    error_mask = ~correct_mask;
    
    if sum(correct_mask) > 0
        scatter3(points(correct_mask, 1), points(correct_mask, 2), points(correct_mask, 3), ...
                1, [0, 0.8, 0], 'filled', 'MarkerFaceAlpha', 0.6);
    end
    
    if sum(error_mask) > 0
        scatter3(points(error_mask, 1), points(error_mask, 2), points(error_mask, 3), ...
                2, [0.8, 0, 0], 'filled', 'MarkerFaceAlpha', 0.8);
    end
    
    title('Analyse des Erreurs');
    xlabel('X'); ylabel('Y'); zlabel('Z');
    legend({'Correct', 'Erreur'}, 'Location', 'best');
    axis equal; grid on;
    view(45, 30);
    
    % Affichage des statistiques
    fprintf('\\n=== Statistiques de Classification ===\\n');
    fprintf('Échantillon: %d\\n', data.sample_id);
    fprintf('Accuracy globale: %.2f%%\\n', data.accuracy * 100);
    fprintf('Nombre de points: %d\\n\\n', data.num_points);
    
    for i = 1:4
        stats_field = sprintf('class_%d', i-1);
        if isfield(data.class_stats, stats_field)
            stats = data.class_stats.(stats_field);
            fprintf('%s:\\n', stats.name);
            fprintf('  Vrais: %d points\\n', stats.true_count);
            fprintf('  Prédits: %d points\\n', stats.pred_count);
            fprintf('  Corrects: %d points\\n', stats.correct_count);
            fprintf('  Precision: %.2f%%\\n', stats.precision * 100);
            fprintf('  Recall: %.2f%%\\n\\n', stats.recall * 100);
        end
    end
end

% Fonction pour charger et visualiser tous les résultats
function visualize_all_results()
    mat_files = dir('pointnet_result_*.mat');
    
    if isempty(mat_files)
        fprintf('Aucun fichier de résultats trouvé.\\n');
        return;
    end
    
    fprintf('Trouvé %d fichiers de résultats.\\n', length(mat_files));
    
    for i = 1:length(mat_files)
        fprintf('\\nVisualisation de %s...\\n', mat_files(i).name);
        visualize_pointnet_results(mat_files(i).name);
        
        if i < length(mat_files)
            input('Appuyez sur Entrée pour continuer...', 's');
            close all;
        end
    end
end
"""
        
        # Sauvegarde du script
        script_path = os.path.join(save_dir, 'visualize_pointnet_results.m')
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(matlab_script)
        
        return script_path
    
    def process_all_samples(self, max_samples=None, save_dir='./matlab_results'):
        """Traite tous les échantillons de test et les exporte."""
        print(f"Export vers MATLAB...")
        
        # Création du dossier de sortie
        os.makedirs(save_dir, exist_ok=True)
        
        # Création du script MATLAB
        script_path = self.create_matlab_script(save_dir)
        
        # Traitement des échantillons
        processed_samples = []
        sample_count = 0
        
        for batch_idx, (points, true_labels) in enumerate(tqdm(self.test_loader, desc="Processing")):
            if max_samples and sample_count >= max_samples:
                break
            
            # Prédiction
            pred_labels, probabilities = self.predict_sample(points)
            
            # Conversion pour traitement
            points_np = points.squeeze(0).numpy()
            true_labels_np = true_labels.squeeze(0).numpy()
            pred_labels_np = pred_labels.squeeze(0)
            probabilities_np = probabilities.squeeze(0)
            
            # Calcul de l'accuracy
            accuracy = np.mean(true_labels_np == pred_labels_np)
            
            # Visualisation Python (preview)
            preview_path = self.visualize_sample_python(
                points_np, true_labels_np, pred_labels_np, sample_count, save_dir
            )
            
            # Export MATLAB
            mat_path = self.export_to_matlab(
                points_np, true_labels_np, pred_labels_np, probabilities_np,
                sample_count, accuracy, save_dir
            )
            
            # Sauvegarde des informations
            sample_info = {
                'sample_id': sample_count,
                'accuracy': float(accuracy),
                'mat_file': mat_path,
                'preview_file': preview_path,
                'class_distribution': {
                    'true': {int(k): int(v) for k, v in zip(*np.unique(true_labels_np, return_counts=True))},
                    'pred': {int(k): int(v) for k, v in zip(*np.unique(pred_labels_np, return_counts=True))}
                }
            }
            
            processed_samples.append(sample_info)
            sample_count += 1
        
        # Sauvegarde du résumé
        summary = {
            'total_samples': sample_count,
            'average_accuracy': np.mean([s['accuracy'] for s in processed_samples]),
            'model_info': {
                'model_path': self.model_path,
                'num_classes': self.config.num_classes,
                'num_points': self.config.num_points
            },
            'samples': processed_samples
        }
        
        summary_path = os.path.join(save_dir, 'export_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Export terminé: {sample_count} échantillons")
        print(f"Accuracy moyenne: {summary['average_accuracy']:.2%}")
        print(f"Script MATLAB: {script_path}")
        print(f"Répertoire: {save_dir}")
        
        return summary


def main():
    """Interface en ligne de commande pour l'export MATLAB."""
    parser = argparse.ArgumentParser(description='Export des résultats PointNet vers MATLAB')
    
    parser.add_argument('--model', type=str, required=True, help='Chemin vers le modèle PointNet (.pth)')
    parser.add_argument('--data', type=str, required=True, help='Répertoire contenant les données de test')
    parser.add_argument('--output', type=str, default='./matlab_results', help='Répertoire de sortie')
    parser.add_argument('--max_samples', type=int, default=None, help='Nombre max échantillons')
    
    args = parser.parse_args()
    
    # Vérifications
    if not os.path.exists(args.model):
        print(f"Erreur: Modèle introuvable: {args.model}")
        return
    
    if not os.path.exists(args.data):
        print(f"Erreur: Données introuvables: {args.data}")
        return
    
    try:
        # Création du visualiseur
        visualizer = PointNetMatlabVisualizer(args.model, args.data)
        
        # Traitement et export
        summary = visualizer.process_all_samples(
            max_samples=args.max_samples,
            save_dir=args.output
        )
        
        print(f"Export MATLAB réussi!")
        
    except Exception as e:
        print(f"Erreur: {e}")


if __name__ == "__main__":
    main()