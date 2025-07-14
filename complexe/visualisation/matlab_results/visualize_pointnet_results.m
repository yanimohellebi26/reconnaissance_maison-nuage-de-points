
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
    fprintf('\n=== Statistiques de Classification ===\n');
    fprintf('Échantillon: %d\n', data.sample_id);
    fprintf('Accuracy globale: %.2f%%\n', data.accuracy * 100);
    fprintf('Nombre de points: %d\n\n', data.num_points);
    
    for i = 1:4
        stats_field = sprintf('class_%d', i-1);
        if isfield(data.class_stats, stats_field)
            stats = data.class_stats.(stats_field);
            fprintf('%s:\n', stats.name);
            fprintf('  Vrais: %d points\n', stats.true_count);
            fprintf('  Prédits: %d points\n', stats.pred_count);
            fprintf('  Corrects: %d points\n', stats.correct_count);
            fprintf('  Precision: %.2f%%\n', stats.precision * 100);
            fprintf('  Recall: %.2f%%\n\n', stats.recall * 100);
        end
    end
end

% Fonction pour charger et visualiser tous les résultats
function visualize_all_results()
    mat_files = dir('pointnet_result_*.mat');
    
    if isempty(mat_files)
        fprintf('Aucun fichier de résultats trouvé.\n');
        return;
    end
    
    fprintf('Trouvé %d fichiers de résultats.\n', length(mat_files));
    
    for i = 1:length(mat_files)
        fprintf('\nVisualisation de %s...\n', mat_files(i).name);
        visualize_pointnet_results(mat_files(i).name);
        
        if i < length(mat_files)
            input('Appuyez sur Entrée pour continuer...', 's');
            close all;
        end
    end
end
