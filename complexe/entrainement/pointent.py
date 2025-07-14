import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os
import json
import time
from datetime import datetime
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# Correction des imports - recherche intelligente des fichiers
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

# Détermination du répertoire racine du projet
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

# Recherche intelligente des fichiers
print(f"Recherche des fichiers...")

dataloader_files = find_files_recursively(project_root, 'pointnet_dataloader.py')
data_prep_files = find_files_recursively(project_root, 'pointnet_data_preparation.py')

# Sélection des fichiers
dataloader_path = None
data_prep_path = None

if dataloader_files:
    for path in dataloader_files:
        if 'preparation_données' in path or path.count(os.sep) == project_root.count(os.sep) + 1:
            dataloader_path = path
            break
    if not dataloader_path:
        dataloader_path = dataloader_files[0]

if data_prep_files:
    for path in data_prep_files:
        if 'preparation_données' in path or path.count(os.sep) == project_root.count(os.sep) + 1:
            data_prep_path = path
            break
    if not data_prep_path:
        data_prep_path = data_prep_files[0]

try:
    # Import du DataLoader
    if dataloader_path and os.path.exists(dataloader_path):
        dataloader_module = import_from_path('pointnet_dataloader', dataloader_path)
        create_dataloaders = dataloader_module.create_dataloaders
        analyze_dataset_balance = dataloader_module.analyze_dataset_balance
        print("DataLoader importé")
    else:
        raise FileNotFoundError(f"DataLoader non trouvé")
    
    # Import de la préparation de données
    if data_prep_path and os.path.exists(data_prep_path):
        data_prep_module = import_from_path('pointnet_data_preparation', data_prep_path)
        print("Data Preparation importé")
    else:
        raise FileNotFoundError(f"Data Preparation non trouvé")
        
except Exception as e:
    print(f"Erreur d'import: {e}")
    sys.exit(1)


class PointNetSegmentation(nn.Module):
    """
    Modèle PointNet pour segmentation sémantique d'architecture italienne.
    Adapté pour 4 classes : walls, roof, doors, windows
    """
    def __init__(self, num_classes=4, num_points=2048, dropout=0.3):
        super(PointNetSegmentation, self).__init__()
        self.num_classes = num_classes
        self.num_points = num_points
        
        # Transformation spatiale (T-Net pour les points d'entrée)
        self.input_transform = SpatialTransformNet(3, 3)
        
        # Transformation des features (T-Net pour les features 64D)
        self.feature_transform = SpatialTransformNet(64, 64)
        
        # Couches de convolution 1D pour extraction de features
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 64, 1)
        self.conv3 = nn.Conv1d(64, 64, 1)
        self.conv4 = nn.Conv1d(64, 128, 1)
        self.conv5 = nn.Conv1d(128, 1024, 1)
        
        # Couches de segmentation
        self.conv6 = nn.Conv1d(1088, 512, 1)  # 1024 (global) + 64 (local)
        self.conv7 = nn.Conv1d(512, 256, 1)
        self.conv8 = nn.Conv1d(256, 128, 1)
        self.conv9 = nn.Conv1d(128, num_classes, 1)
        
        # Normalisation par batch
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(64)
        self.bn4 = nn.BatchNorm1d(128)
        self.bn5 = nn.BatchNorm1d(1024)
        self.bn6 = nn.BatchNorm1d(512)
        self.bn7 = nn.BatchNorm1d(256)
        self.bn8 = nn.BatchNorm1d(128)
        
        # Dropout pour régularisation
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        """
        Forward pass du modèle PointNet pour segmentation.
        
        Args:
            x: Tensor de forme (batch_size, num_points, 3)
        
        Returns:
            out: Tensor de forme (batch_size, num_classes, num_points)
            trans_input: Matrice de transformation des points d'entrée
            trans_feat: Matrice de transformation des features
        """
        batch_size, num_points, _ = x.size()
        
        # Transposition pour conv1d: (batch, channels, points)
        x = x.transpose(2, 1)  # (batch_size, 3, num_points)
        
        # Transformation spatiale des points d'entrée
        trans_input = self.input_transform(x)
        x = torch.bmm(trans_input, x)
        
        # Première série de convolutions
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        
        # Sauvegarde des features locales pour la segmentation
        local_features = x
        
        # Transformation des features
        trans_feat = self.feature_transform(x)
        x = torch.bmm(trans_feat, x)
        
        # Extraction de features plus profondes
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        
        # Features globales par max pooling
        global_features = torch.max(x, 2, keepdim=True)[0]  # (batch_size, 1024, 1)
        
        # Expansion des features globales pour chaque point
        global_features = global_features.expand(-1, -1, num_points)  # (batch_size, 1024, num_points)
        
        # Concaténation features globales + locales
        x = torch.cat([local_features, global_features], 1)  # (batch_size, 1088, num_points)
        
        # Couches de segmentation
        x = F.relu(self.bn6(self.conv6(x)))
        x = self.dropout(x)
        x = F.relu(self.bn7(self.conv7(x)))
        x = self.dropout(x)
        x = F.relu(self.bn8(self.conv8(x)))
        x = self.conv9(x)  # (batch_size, num_classes, num_points)
        
        return x, trans_input, trans_feat


class SpatialTransformNet(nn.Module):
    """
    Réseau de transformation spatiale (T-Net) pour PointNet.
    """
    def __init__(self, input_dim, output_dim):
        super(SpatialTransformNet, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Couches de convolution
        self.conv1 = nn.Conv1d(input_dim, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        
        # Couches fully connected
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, output_dim * output_dim)
        
        # Normalisation par batch
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)
        
        # Dropout
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # Extraction de features
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        
        # Max pooling global
        x = torch.max(x, 2)[0]
        
        # Couches fully connected
        x = F.relu(self.bn4(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.dropout(x)
        x = self.fc3(x)
        
        # Reshape vers matrice de transformation
        x = x.view(batch_size, self.output_dim, self.output_dim)
        
        # Ajouter la matrice identité pour stabilité
        identity = torch.eye(self.output_dim, device=x.device).unsqueeze(0).repeat(batch_size, 1, 1)
        x = x + identity
        
        return x


class PointNetLoss(nn.Module):
    """
    Loss function adaptée pour PointNet avec régularisation des transformations.
    Optimisée pour l'architecture italienne avec 4 classes.
    """
    def __init__(self, class_weights=None, alpha=0.001):
        super(PointNetLoss, self).__init__()
        self.alpha = alpha
        
        if class_weights is not None:
            self.seg_loss = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.seg_loss = nn.CrossEntropyLoss()
    
    def forward(self, pred, target, trans_feat):
        # Loss de segmentation
        seg_loss = self.seg_loss(pred, target)
        
        # Régularisation de la matrice de transformation
        batch_size = trans_feat.size(0)
        device = trans_feat.device
        
        identity = torch.eye(64, device=device).unsqueeze(0).repeat(batch_size, 1, 1)
        
        reg_loss = torch.mean(torch.norm(
            torch.bmm(trans_feat, trans_feat.transpose(2, 1)) - identity,
            dim=(1, 2)
        ))
        
        total_loss = seg_loss + self.alpha * reg_loss
        
        return total_loss, seg_loss, reg_loss


class PointNetTrainer:
    """
    Classe d'entraînement pour PointNet sur l'architecture italienne - 4 classes.
    """
    def __init__(self, model, train_loader, val_loader, test_loader, dataset_info, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.dataset_info = dataset_info
        self.config = config
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        class_weights = dataset_info['class_weights'].to(self.device)
        self.criterion = PointNetLoss(class_weights=class_weights, alpha=config.reg_weight)
        
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=config.scheduler_step,
            gamma=config.scheduler_gamma
        )
        
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.learning_rates = []
        
        self.best_val_acc = 0.0
        self.best_epoch = 0
        
        self.writer = SummaryWriter(log_dir=config.log_dir)
        
        self.save_config()
        
        print(f"Trainer initialisé - {self.dataset_info['num_classes']} classes, {self.dataset_info['num_points']} points")
    
    def save_config(self):
        config_dict = {
            'model_config': {
                'num_classes': self.model.num_classes,
                'num_points': self.model.num_points,
                'dropout': self.config.dropout
            },
            'training_config': {
                'batch_size': self.config.batch_size,
                'learning_rate': self.config.learning_rate,
                'epochs': self.config.epochs,
                'weight_decay': self.config.weight_decay,
                'reg_weight': self.config.reg_weight
            },
            'dataset_info': {
                'num_classes': self.dataset_info['num_classes'],
                'num_points': self.dataset_info['num_points'],
                'label_mapping': self.dataset_info['label_mapping'],
                'train_size': self.dataset_info['train_size'],
                'val_size': self.dataset_info['val_size']
            }
        }
        
        config_path = os.path.join(self.config.save_dir, 'training_config.json')
        with open(config_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    def train_epoch(self):
        self.model.train()
        
        total_loss = 0.0
        total_seg_loss = 0.0
        total_reg_loss = 0.0
        total_correct = 0
        total_points = 0
        
        pbar = tqdm(self.train_loader, desc="Training")
        
        for batch_idx, (points, labels) in enumerate(pbar):
            points = points.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            pred, trans_input, trans_feat = self.model(points)
            
            loss, seg_loss, reg_loss = self.criterion(pred, labels, trans_feat)
            
            loss.backward()
            self.optimizer.step()
            
            pred_labels = pred.argmax(dim=1)
            correct = (pred_labels == labels).sum().item()
            
            total_loss += loss.item()
            total_seg_loss += seg_loss.item()
            total_reg_loss += reg_loss.item()
            total_correct += correct
            total_points += labels.numel()
            
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{correct/labels.numel():.4f}'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        avg_seg_loss = total_seg_loss / len(self.train_loader)
        avg_reg_loss = total_reg_loss / len(self.train_loader)
        avg_accuracy = total_correct / total_points
        
        return avg_loss, avg_seg_loss, avg_reg_loss, avg_accuracy
    
    def validate_epoch(self):
        self.model.eval()
        
        total_loss = 0.0
        total_correct = 0
        total_points = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation")
            
            for points, labels in pbar:
                points = points.to(self.device)
                labels = labels.to(self.device)
                
                pred, trans_input, trans_feat = self.model(points)
                
                loss, seg_loss, reg_loss = self.criterion(pred, labels, trans_feat)
                
                pred_labels = pred.argmax(dim=1)
                correct = (pred_labels == labels).sum().item()
                
                total_loss += loss.item()
                total_correct += correct
                total_points += labels.numel()
                
                all_predictions.extend(pred_labels.cpu().numpy().flatten())
                all_labels.extend(labels.cpu().numpy().flatten())
                
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{correct/labels.numel():.4f}'
                })
        
        avg_loss = total_loss / len(self.val_loader)
        avg_accuracy = total_correct / total_points
        
        return avg_loss, avg_accuracy, all_predictions, all_labels
    
    def train(self):
        print(f"Début entraînement - {self.config.epochs} époques...")
        
        start_time = time.time()
        
        for epoch in range(self.config.epochs):
            epoch_start = time.time()
            
            print(f"\nÉpoque {epoch+1}/{self.config.epochs}")
            print(f"Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            train_loss, train_seg_loss, train_reg_loss, train_acc = self.train_epoch()
            
            val_loss, val_acc, val_pred, val_true = self.validate_epoch()
            
            self.scheduler.step()
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            self.learning_rates.append(self.optimizer.param_groups[0]['lr'])
            
            self.writer.add_scalar('Loss/Train', train_loss, epoch)
            self.writer.add_scalar('Loss/Train_Seg', train_seg_loss, epoch)
            self.writer.add_scalar('Loss/Train_Reg', train_reg_loss, epoch)
            self.writer.add_scalar('Loss/Val', val_loss, epoch)
            self.writer.add_scalar('Accuracy/Train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/Val', val_acc, epoch)
            self.writer.add_scalar('Learning_Rate', self.optimizer.param_groups[0]['lr'], epoch)
            
            epoch_time = time.time() - epoch_start
            
            print(f"Résultats époque {epoch+1}:")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
            print(f"  Temps: {epoch_time:.1f}s")
            
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self.save_checkpoint(epoch, is_best=True)
                print(f"Nouveau meilleur modèle! Acc: {val_acc:.4f}")
            
            if (epoch + 1) % self.config.save_frequency == 0:
                self.save_checkpoint(epoch, is_best=False)
            
            if hasattr(self.config, 'early_stopping') and self.config.early_stopping:
                if epoch - self.best_epoch >= self.config.patience:
                    print(f"Early stopping à l'époque {epoch+1}")
                    break
        
        total_time = time.time() - start_time
        print(f"\nEntraînement terminé!")
        print(f"Temps total: {total_time/3600:.1f}h")
        print(f"Meilleure accuracy: {self.best_val_acc:.4f} (époque {self.best_epoch+1})")
        
        self.evaluate_model()
        self.plot_training_history()
        
        self.writer.close()
    
    def save_checkpoint(self, epoch, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_acc': self.best_val_acc,
            'best_epoch': self.best_epoch,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies,
            'config': self.config.__dict__,
            'dataset_info': self.dataset_info
        }
        
        checkpoint_path = os.path.join(self.config.save_dir, f'checkpoint_epoch_{epoch+1}.pth')
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = os.path.join(self.config.save_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
    
    def evaluate_model(self):
        print(f"\nÉvaluation sur dataset test...")
        
        self.model.eval()
        total_correct = 0
        total_points = 0
        all_predictions = []
        all_labels = []
        class_correct = torch.zeros(self.dataset_info['num_classes'])
        class_total = torch.zeros(self.dataset_info['num_classes'])
        
        with torch.no_grad():
            for points, labels in tqdm(self.test_loader, desc="Test"):
                points = points.to(self.device)
                labels = labels.to(self.device)
                
                pred, _, _ = self.model(points)
                pred_labels = pred.argmax(dim=1)
                
                correct = (pred_labels == labels).sum().item()
                total_correct += correct
                total_points += labels.numel()
                
                for c in range(self.dataset_info['num_classes']):
                    class_mask = (labels == c)
                    class_correct[c] += (pred_labels[class_mask] == labels[class_mask]).sum().item()
                    class_total[c] += class_mask.sum().item()
                
                all_predictions.extend(pred_labels.cpu().numpy().flatten())
                all_labels.extend(labels.cpu().numpy().flatten())
        
        test_accuracy = total_correct / total_points
        class_accuracies = class_correct / (class_total + 1e-7)
        
        print(f"Résultats du test:")
        print(f"  Accuracy globale: {test_accuracy:.4f}")
        print(f"  Accuracy par classe:")
        
        label_names = list(self.dataset_info['label_mapping'].keys())
        for i, (name, acc) in enumerate(zip(label_names, class_accuracies)):
            print(f"    {name}: {acc:.4f}")
        
        self.plot_confusion_matrix(all_labels, all_predictions, label_names)
        
        report = classification_report(
            all_labels, all_predictions,
            target_names=label_names,
            digits=4
        )
        print(f"\nRapport de classification:")
        print(report)
        
        report_path = os.path.join(self.config.save_dir, 'test_results.txt')
        with open(report_path, 'w') as f:
            f.write(f"Test Accuracy: {test_accuracy:.4f}\n\n")
            f.write("Class Accuracies:\n")
            for name, acc in zip(label_names, class_accuracies):
                f.write(f"  {name}: {acc:.4f}\n")
            f.write(f"\nClassification Report:\n{report}")
        
        return test_accuracy
    
    def plot_confusion_matrix(self, y_true, y_pred, class_names):
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Matrice de Confusion - Architecture Italienne (4 Classes)')
        plt.ylabel('Labels Vrais')
        plt.xlabel('Prédictions')
        plt.xticks(rotation=45)
        plt.yticks(rotation=45)
        plt.tight_layout()
        
        confusion_path = os.path.join(self.config.save_dir, 'confusion_matrix.png')
        plt.savefig(confusion_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Matrice de confusion sauvegardée: {confusion_path}")
    
    def plot_training_history(self):
        # Correction pour éviter l'erreur de dimensions
        min_length = min(len(self.train_losses), len(self.learning_rates))
        epochs = range(1, min_length + 1)
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss curves
        ax1.plot(epochs, self.train_losses[:min_length], 'b-', label='Train')
        ax1.plot(epochs, self.val_losses[:min_length], 'r-', label='Validation')
        ax1.set_title('Courbes de Loss')
        ax1.set_xlabel('Époque')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy curves
        ax2.plot(epochs, self.train_accuracies[:min_length], 'b-', label='Train')
        ax2.plot(epochs, self.val_accuracies[:min_length], 'r-', label='Validation')
        ax2.set_title('Courbes de Précision')
        ax2.set_xlabel('Époque')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        # Learning rate
        ax3.plot(epochs, self.learning_rates[:min_length], 'g-')
        ax3.set_title('Learning Rate')
        ax3.set_xlabel('Époque')
        ax3.set_ylabel('Learning Rate')
        ax3.set_yscale('log')
        ax3.grid(True)
        
        # Metrics summary
        ax4.axis('off')
        summary_text = f"""
Résumé entraînement (4 Classes):

Meilleur modèle:
  Époque: {self.best_epoch + 1}
  Accuracy: {self.best_val_acc:.4f}

Performance finale:
  Train Acc: {self.train_accuracies[-1]:.4f}
  Val Acc: {self.val_accuracies[-1]:.4f}
  
Configuration:
  Batch size: {self.config.batch_size}
  Learning rate: {self.config.learning_rate}
  Classes: {self.dataset_info['num_classes']}
  Points: {self.dataset_info['num_points']}
        """
        
        ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        
        history_path = os.path.join(self.config.save_dir, 'training_history.png')
        plt.savefig(history_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Graphiques d'entraînement sauvegardés: {history_path}")


class TrainingConfig:
    """Configuration d'entraînement pour PointNet 4 classes."""
    def __init__(self):
        self.num_classes = 4
        self.num_points = 2048
        self.dropout = 0.3
        
        self.batch_size = 16
        self.epochs = 100
        self.learning_rate = 0.001
        self.weight_decay = 1e-4
        self.reg_weight = 0.001
        
        self.scheduler_step = 30
        self.scheduler_gamma = 0.5
        
        self.early_stopping = True
        self.patience = 15
        
        self.save_frequency = 10
        self.save_dir = './checkpoints_4classes'
        self.log_dir = './logs_4classes'
        
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)


def train_pointnet_4classes(data_dir, config=None):
    """
    Fonction principale d'entraînement PointNet pour 4 classes italiennes.
    """
    print("Entraînement PointNet - 4 Classes Italiennes")
    
    if config is None:
        config = TrainingConfig()
    
    print("Chargement des données...")
    try:
        train_loader, val_loader, test_loader, dataset_info = create_dataloaders(
            data_dir, 
            batch_size=config.batch_size,
            num_workers=4
        )
    except Exception as e:
        print(f"Erreur lors du chargement des données: {e}")
        return
    
    if dataset_info['num_classes'] != 4:
        print(f"Erreur: Dataset a {dataset_info['num_classes']} classes, attendu 4")
        return
    
    print(f"Données chargées:")
    print(f"  Classes: {list(dataset_info['label_mapping'].keys())}")
    print(f"  Train: {dataset_info['train_size']} échantillons")
    print(f"  Val: {dataset_info['val_size']} échantillons")
    print(f"  Test: {dataset_info['test_size']} échantillons")
    
    print("\nCréation du modèle PointNet...")
    model = PointNetSegmentation(
        num_classes=config.num_classes,
        num_points=config.num_points,
        dropout=config.dropout
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Modèle créé:")
    print(f"  Paramètres totaux: {total_params:,}")
    print(f"  Paramètres entraînables: {trainable_params:,}")
    print(f"  Classes: {config.num_classes}")
    print(f"  Points par échantillon: {config.num_points}")
    
    print("\nInitialisation du trainer...")
    trainer = PointNetTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        dataset_info=dataset_info,
        config=config
    )
    
    print("\nDébut de l'entraînement...")
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\nEntraînement interrompu par l'utilisateur")
        print("Sauvegarde du modèle actuel...")
        trainer.save_checkpoint(len(trainer.train_losses), is_best=False)
    except Exception as e:
        print(f"\nErreur pendant l'entraînement: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\nEntraînement terminé avec succès!")
    return trainer


def resume_training(checkpoint_path, data_dir, additional_epochs=50):
    """
    Reprend l'entraînement depuis un checkpoint.
    """
    print(f"Reprise de l'entraînement depuis: {checkpoint_path}")
    
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint introuvable: {checkpoint_path}")
        return
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    config_dict = checkpoint['config']
    config = TrainingConfig()
    for key, value in config_dict.items():
        if hasattr(config, key):
            setattr(config, key, value)
    
    config.epochs += additional_epochs
    
    train_loader, val_loader, test_loader, dataset_info = create_dataloaders(
        data_dir, batch_size=config.batch_size
    )
    
    model = PointNetSegmentation(
        num_classes=config.num_classes,
        num_points=config.num_points,
        dropout=config.dropout
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    trainer = PointNetTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        dataset_info=dataset_info,
        config=config
    )
    
    trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    trainer.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    trainer.best_val_acc = checkpoint['best_val_acc']
    trainer.best_epoch = checkpoint['best_epoch']
    trainer.train_losses = checkpoint['train_losses']
    trainer.val_losses = checkpoint['val_losses']
    trainer.train_accuracies = checkpoint['train_accuracies']
    trainer.val_accuracies = checkpoint['val_accuracies']
    
    start_epoch = checkpoint['epoch'] + 1
    print(f"Reprise depuis l'époque {start_epoch}")
    print(f"Meilleure accuracy précédente: {trainer.best_val_acc:.4f}")
    
    trainer.train()
    
    return trainer


def evaluate_saved_model(model_path, data_dir):
    """
    Évalue un modèle sauvegardé sur le dataset de test.
    """
    print(f"Évaluation du modèle: {model_path}")
    
    checkpoint = torch.load(model_path, map_location='cpu')
    
    config_dict = checkpoint['config']
    config = TrainingConfig()
    for key, value in config_dict.items():
        if hasattr(config, key):
            setattr(config, key, value)
    
    _, _, test_loader, dataset_info = create_dataloaders(
        data_dir, batch_size=config.batch_size
    )
    
    model = PointNetSegmentation(
        num_classes=config.num_classes,
        num_points=config.num_points,
        dropout=config.dropout
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    total_correct = 0
    total_points = 0
    class_correct = torch.zeros(4)
    class_total = torch.zeros(4)
    
    print("Évaluation en cours...")
    with torch.no_grad():
        for points, labels in tqdm(test_loader, desc="Test"):
            points = points.to(device)
            labels = labels.to(device)
            
            pred, _, _ = model(points)
            pred_labels = pred.argmax(dim=1)
            
            correct = (pred_labels == labels).sum().item()
            total_correct += correct
            total_points += labels.numel()
            
            for c in range(4):
                class_mask = (labels == c)
                class_correct[c] += (pred_labels[class_mask] == labels[class_mask]).sum().item()
                class_total[c] += class_mask.sum().item()
    
    test_accuracy = total_correct / total_points
    class_accuracies = class_correct / (class_total + 1e-7)
    
    print(f"\nRésultats de l'évaluation:")
    print(f"  Accuracy globale: {test_accuracy:.4f}")
    print(f"  Accuracy par classe:")
    
    class_names = ['walls', 'roof', 'doors', 'windows']
    for i, (name, acc) in enumerate(zip(class_names, class_accuracies)):
        print(f"    {name}: {acc:.4f}")
    
    return test_accuracy, class_accuracies


def main():
    """
    Fonction principale avec interface en ligne de commande.
    """
    parser = argparse.ArgumentParser(description='Entraînement PointNet pour maisons italiennes (4 classes)')
    
    parser.add_argument('--data_dir', type=str, required=True, help='Répertoire contenant les données préparées')
    parser.add_argument('--train', action='store_true', help='Lancer l\'entraînement')
    parser.add_argument('--resume', type=str, help='Reprendre l\'entraînement depuis un checkpoint')
    parser.add_argument('--evaluate', type=str, help='Évaluer un modèle sauvegardé')
    parser.add_argument('--analyze', action='store_true', help='Analyser l\'équilibre du dataset')
    
    parser.add_argument('--epochs', type=int, default=100, help='Nombre d\'époques')
    parser.add_argument('--batch_size', type=int, default=16, help='Taille des batches')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--dropout', type=float, default=0.3, help='Taux de dropout')
    parser.add_argument('--save_dir', type=str, default='./checkpoints_4classes', help='Répertoire de sauvegarde')
    
    args = parser.parse_args()
    
    if not any([args.train, args.resume, args.evaluate, args.analyze]):
        print("Erreur: Vous devez spécifier --train, --resume, --evaluate ou --analyze")
        parser.print_help()
        return
    
    if not os.path.exists(args.data_dir):
        print(f"Erreur: Répertoire de données introuvable: {args.data_dir}")
        return
    
    config = TrainingConfig()
    config.epochs = args.epochs
    config.batch_size = args.batch_size
    config.learning_rate = args.lr
    config.dropout = args.dropout
    config.save_dir = args.save_dir
    
    try:
        if args.train:
            print("Lancement de l'entraînement...")
            trainer = train_pointnet_4classes(args.data_dir, config)
            
        elif args.resume:
            print("Reprise de l'entraînement...")
            trainer = resume_training(args.resume, args.data_dir)
            
        elif args.evaluate:
            print("Évaluation du modèle...")
            test_acc, class_accs = evaluate_saved_model(args.evaluate, args.data_dir)
            
        elif args.analyze:
            print("Analyse du dataset...")
            analyze_dataset_balance(args.data_dir)
            
        print(f"\nOpération terminée avec succès!")
        
    except KeyboardInterrupt:
        print(f"\nOpération interrompue par l'utilisateur")
    except Exception as e:
        print(f"\nErreur: {e}")


if __name__ == "__main__":
    main()