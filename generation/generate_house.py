import bpy
import bmesh
import random
import mathutils
from mathutils import Vector
import os
import math

class RealisticHouseGenerator:

    def __init__(self):
        # Configuration des dimensions de base
        self.wall_thickness = 0.20
        self.wall_height = 2.5
        
        # Plages de variations pour les dimensions des maisons
        self.width_range = (5.0, 10.0)
        self.depth_range = (5.0, 12.0)
        self.height_range = (2.4, 3.2)
        self.thickness_range = (0.15, 0.35)
        
        # Configuration réaliste des portes
        self.door_width_range = (0.8, 1.0)      # Largeur standard des portes
        self.door_height_range = (2.0, 2.1)     # Hauteur standard des portes
        self.door_base_height = 0.0             # Les portes partent du sol
        
        # Configuration réaliste des fenêtres
        self.window_width_range = (0.6, 1.8)               # Largeur des fenêtres
        self.window_height_range = (0.8, 1.4)              # Hauteur des fenêtres
        self.window_base_height_range = (0.8, 1.2)         # Hauteur d'appui de fenêtre
        self.window_top_clearance = 0.3                    # Distance minimale du haut du mur
        
        # Contraintes architecturales réalistes
        self.min_wall_length_for_opening = 1.5             # Longueur minimale de mur pour une ouverture
        self.min_distance_between_openings = 0.5           # Distance minimale entre ouvertures
        self.min_wall_section = 0.4                        # Section minimale de mur de chaque côté
        self.max_opening_ratio = 0.6                       # Ratio maximal ouverture/mur
        
        # Limites réalistes du nombre d'ouvertures
        self.max_doors_per_house = 2                       # Maximum 2 portes par maison
        self.max_windows_per_wall = 3                      # Maximum 3 fenêtres par mur
        self.max_openings_per_wall = 4                     # Maximum total d'ouvertures par mur
        
        self.setup_materials()
    
    def setup_materials(self):

        # Matériau pour les murs (gris béton)
        wall_material = bpy.data.materials.new(name="Wall_Material")
        wall_material.use_nodes = True
        wall_material.node_tree.nodes.clear()
        
        output_node = wall_material.node_tree.nodes.new(type='ShaderNodeOutputMaterial')
        diffuse_node = wall_material.node_tree.nodes.new(type='ShaderNodeBsdfDiffuse')
        diffuse_node.inputs['Color'].default_value = (0.7, 0.7, 0.7, 1.0)  # Gris pour murs
        
        wall_material.node_tree.links.new(diffuse_node.outputs['BSDF'], output_node.inputs['Surface'])
        self.wall_material = wall_material
        
        # Matériau pour les ouvertures (noir)
        opening_material = bpy.data.materials.new(name="Opening_Material")
        opening_material.use_nodes = True
        opening_material.node_tree.nodes.clear()
        
        output_node = opening_material.node_tree.nodes.new(type='ShaderNodeOutputMaterial')
        diffuse_node = opening_material.node_tree.nodes.new(type='ShaderNodeBsdfDiffuse')
        diffuse_node.inputs['Color'].default_value = (0.1, 0.1, 0.1, 1.0)  # Noir pour ouvertures
        
        opening_material.node_tree.links.new(diffuse_node.outputs['BSDF'], output_node.inputs['Surface'])
        self.opening_material = opening_material
    
    def clear_scene(self):
        bpy.ops.object.select_all(action='DESELECT')
        for obj in bpy.context.scene.objects:
            if obj.type == 'MESH':
                obj.select_set(True)
        bpy.ops.object.delete()
    
    def calculate_wall_length(self, start_point, end_point):
        dx = end_point[0] - start_point[0]
        dy = end_point[1] - start_point[1]
        return math.sqrt(dx*dx + dy*dy)
    
    def generate_floor_plan(self, plan_type="rectangle"):
        """
        Args:
            plan_type (str): Type de plan - "rectangle", "L_shape", "U_shape", "square"
        
        Returns:
            list: Liste de points définissant le contour de la maison
        """
        width = random.uniform(*self.width_range)
        depth = random.uniform(*self.depth_range)
        
        if plan_type == "rectangle":
            points = [
                (0, 0),
                (width, 0),
                (width, depth),
                (0, depth)
            ]
        
        elif plan_type == "L_shape":
            # Plan en L avec proportions réalistes
            cut_width = width * random.uniform(0.4, 0.7)
            cut_depth = depth * random.uniform(0.4, 0.7)
            
            points = [
                (0, 0),
                (width, 0),
                (width, cut_depth),
                (cut_width, cut_depth),
                (cut_width, depth),
                (0, depth)
            ]
        
        elif plan_type == "U_shape":
            # Plan en U avec ouverture réaliste
            inner_width = width * random.uniform(0.25, 0.4)
            inner_depth = depth * random.uniform(0.5, 0.8)
            side_width = (width - inner_width) / 2
            
            points = [
                (0, 0),
                (width, 0),
                (width, depth),
                (width - side_width, depth),
                (width - side_width, inner_depth),
                (side_width, inner_depth),
                (side_width, depth),
                (0, depth)
            ]
        
        else:  # square
            size = min(width, depth)
            # Ajout d'une légère variation pour éviter les carrés parfaits
            size_variation = size * random.uniform(0.9, 1.1)
            points = [
                (0, 0),
                (size, 0),
                (size, size_variation),
                (0, size_variation)
            ]
        
        return points
    
    def create_wall_mesh(self, start_point, end_point, height, thickness):
        """
        Crée un mur solide entre deux points.
        """
        # Calcul du vecteur direction et perpendiculaire
        direction = Vector((end_point[0] - start_point[0], end_point[1] - start_point[1], 0))
        direction.normalize()
        perpendicular = Vector((-direction.y, direction.x, 0)) * (thickness / 2)
        
        # Points de base du mur
        base_points = [
            Vector((start_point[0], start_point[1], 0)) + perpendicular,
            Vector((start_point[0], start_point[1], 0)) - perpendicular,
            Vector((end_point[0], end_point[1], 0)) - perpendicular,
            Vector((end_point[0], end_point[1], 0)) + perpendicular
        ]
        
        # Création du mesh avec bmesh
        bm = bmesh.new()
        
        # Vertices de base et du haut
        base_verts = [bm.verts.new(point) for point in base_points]
        top_verts = [bm.verts.new(point + Vector((0, 0, height))) for point in base_points]
        
        # Faces du mur
        bm.faces.new(base_verts)  # Base
        bm.faces.new(top_verts[::-1])  # Sommet
        
        # Faces latérales
        for i in range(4):
            next_i = (i + 1) % 4
            bm.faces.new([base_verts[i], base_verts[next_i], top_verts[next_i], top_verts[i]])
        
        bm.normal_update()
        return bm
    
    def validate_opening_constraints(self, wall_length, opening_width, position, existing_openings):
        """
        Valide qu'une ouverture respecte les contraintes architecturales.
        """
        # Calcul de la position absolue de l'ouverture
        opening_start = position - (opening_width / wall_length) / 2
        opening_end = position + (opening_width / wall_length) / 2
        
        # Vérification des marges minimales
        if opening_start < (self.min_wall_section / wall_length):
            return False
        if opening_end > (1.0 - self.min_wall_section / wall_length):
            return False
        
        # Vérification du ratio maximal d'ouverture
        total_opening_width = opening_width
        for start, end in existing_openings:
            total_opening_width += (end - start) * wall_length
        
        if total_opening_width / wall_length > self.max_opening_ratio:
            return False
        
        # Vérification des distances entre ouvertures
        for start, end in existing_openings:
            if not (opening_end < start - (self.min_distance_between_openings / wall_length) or 
                   opening_start > end + (self.min_distance_between_openings / wall_length)):
                return False
        
        return True
    
    def add_realistic_opening(self, wall_bmesh, wall_length, wall_height, opening_type="window", 
                            position_ratio=0.5, existing_openings=None, wall_start_point=None, 
                            wall_end_point=None, wall_thickness=0.2):
        """
        Ajoute une ouverture réaliste (porte ou fenêtre) dans un mur.
        """
        if existing_openings is None:
            existing_openings = []
        
        # Définition des dimensions selon le type d'ouverture
        if opening_type == "door":
            width = random.uniform(*self.door_width_range)
            height = random.uniform(*self.door_height_range)
            base_height = self.door_base_height
            
            # Vérification que la porte ne dépasse pas 90% de la hauteur du mur
            if height > wall_height * 0.9:
                height = wall_height * 0.9
        
        else:  # window
            width = random.uniform(*self.window_width_range)
            height = random.uniform(*self.window_height_range)
            base_height = random.uniform(*self.window_base_height_range)
            
            # Vérification que la fenêtre ne touche pas le plafond
            if base_height + height > wall_height - self.window_top_clearance:
                height = wall_height - base_height - self.window_top_clearance
                if height < 0.5:  # Fenêtre trop petite
                    return False, None, None
        
        # Validation des contraintes architecturales
        if not self.validate_opening_constraints(wall_length, width, position_ratio, existing_openings):
            return False, None, None
        
        # Recherche de la face principale du mur (façade extérieure)
        largest_face = max(wall_bmesh.faces, key=lambda f: f.calc_area())
        face_verts = list(largest_face.verts)
        
        # Tri des vertices pour identifier les coins de la façade
        sorted_verts = sorted(face_verts, key=lambda v: (v.co.z, v.co.x + v.co.y))
        
        if len(sorted_verts) < 4:
            return False, None, None
        
        # Identification des coins de la façade
        bottom_left = sorted_verts[0].co
        bottom_right = sorted_verts[1].co
        top_right = sorted_verts[3].co
        top_left = sorted_verts[2].co
        
        # Vecteurs de référence
        horizontal_vec = bottom_right - bottom_left
        vertical_vec = top_left - bottom_left
        
        # Calcul de la position de l'ouverture
        width_ratio = width / horizontal_vec.length
        height_ratio = height / vertical_vec.length
        base_ratio = base_height / vertical_vec.length
        
        opening_start_ratio = position_ratio - width_ratio / 2
        opening_end_ratio = position_ratio + width_ratio / 2
        
        # Définition des points de l'ouverture sur la façade
        opening_corners = [
            bottom_left + horizontal_vec * opening_start_ratio + vertical_vec * base_ratio,
            bottom_left + horizontal_vec * opening_end_ratio + vertical_vec * base_ratio,
            bottom_left + horizontal_vec * opening_end_ratio + vertical_vec * (base_ratio + height_ratio),
            bottom_left + horizontal_vec * opening_start_ratio + vertical_vec * (base_ratio + height_ratio)
        ]
        
        # Création des nouveaux vertices pour l'ouverture dans le mur
        opening_verts = [wall_bmesh.verts.new(corner) for corner in opening_corners]
        
        # Suppression de la face originale
        wall_bmesh.faces.remove(largest_face)
        
        # Reconstruction des faces autour de l'ouverture
        # Face inférieure (sous l'ouverture)
        if base_ratio > 0.05:
            wall_bmesh.faces.new([
                sorted_verts[0], sorted_verts[1],
                opening_verts[1], opening_verts[0]
            ])
        
        # Face supérieure (au-dessus de l'ouverture)
        if base_ratio + height_ratio < 0.95:
            wall_bmesh.faces.new([
                opening_verts[2], opening_verts[3],
                sorted_verts[2], sorted_verts[3]
            ])
        
        # Face gauche
        if opening_start_ratio > 0.05:
            wall_bmesh.faces.new([
                sorted_verts[0], opening_verts[0],
                opening_verts[3], sorted_verts[2]
            ])
        
        # Face droite
        if opening_end_ratio < 0.95:
            wall_bmesh.faces.new([
                opening_verts[1], sorted_verts[1],
                sorted_verts[3], opening_verts[2]
            ])
        
        wall_bmesh.normal_update()
        wall_bmesh.faces.ensure_lookup_table()
        
        # Création d'un objet séparé pour visualiser l'ouverture
        opening_mesh_data = self.create_opening_fill(opening_corners, wall_thickness)
        
        return True, (opening_start_ratio, opening_end_ratio), opening_mesh_data
    
    def create_opening_fill(self, opening_corners, wall_thickness):
        """
        Crée un objet de remplissage pour visualiser l'ouverture.
        """
        # Calcul du vecteur de profondeur (perpendiculaire à la façade)
        if len(opening_corners) >= 4:
            # Vecteur horizontal et vertical de l'ouverture
            horizontal = opening_corners[1] - opening_corners[0]
            vertical = opening_corners[3] - opening_corners[0]
            
            # Vecteur de profondeur (produit vectoriel)
            depth_vector = horizontal.cross(vertical).normalized() * wall_thickness
            
            # Création du mesh de remplissage
            fill_bm = bmesh.new()
            
            # Vertices avant (façade)
            front_verts = [fill_bm.verts.new(corner) for corner in opening_corners]
            
            # Vertices arrière (intérieur)
            back_verts = [fill_bm.verts.new(corner + depth_vector) for corner in opening_corners]
            
            # Faces de l'ouverture
            # Face avant
            fill_bm.faces.new(front_verts)
            
            # Face arrière
            fill_bm.faces.new(back_verts[::-1])
            
            # Faces latérales (encadrement de l'ouverture)
            for i in range(4):
                next_i = (i + 1) % 4
                fill_bm.faces.new([
                    front_verts[i], front_verts[next_i],
                    back_verts[next_i], back_verts[i]
                ])
            
            fill_bm.normal_update()
            return fill_bm
        
        return None
    
    def plan_house_openings(self, floor_plan, wall_heights):
       
        opening_plan = {}
        total_doors = 0
        
        # Calcul des longueurs de mur
        wall_lengths = []
        for i in range(len(floor_plan)):
            start = floor_plan[i]
            end = floor_plan[(i + 1) % len(floor_plan)]
            length = self.calculate_wall_length(start, end)
            wall_lengths.append(length)
        
        # Attribution des portes (priorité aux murs les plus longs)
        wall_indices_by_length = sorted(range(len(wall_lengths)), 
                                      key=lambda i: wall_lengths[i], reverse=True)
        
        for wall_idx in wall_indices_by_length:
            if (total_doors < self.max_doors_per_house and 
                wall_lengths[wall_idx] >= self.min_wall_length_for_opening):
                
                if wall_idx not in opening_plan:
                    opening_plan[wall_idx] = []
                
                # Ajout d'une porte avec position aléatoire mais centrée
                door_position = random.uniform(0.3, 0.7)
                opening_plan[wall_idx].append(("door", door_position))
                total_doors += 1
        
        # Attribution des fenêtres aux murs restants
        for wall_idx, length in enumerate(wall_lengths):
            if length >= self.min_wall_length_for_opening:
                if wall_idx not in opening_plan:
                    opening_plan[wall_idx] = []
                
                # Nombre de fenêtres basé sur la longueur du mur
                max_windows = min(self.max_windows_per_wall, int(length // 2))
                num_windows = random.randint(0, max_windows)
                
                # Répartition équilibrée des fenêtres
                if num_windows > 0:
                    positions = []
                    if num_windows == 1:
                        positions = [random.uniform(0.3, 0.7)]
                    elif num_windows == 2:
                        positions = [random.uniform(0.2, 0.4), random.uniform(0.6, 0.8)]
                    else:
                        # Distribution équilibrée pour 3+ fenêtres
                        for i in range(num_windows):
                            pos = 0.15 + (0.7 * (i + 1) / (num_windows + 1))
                            positions.append(pos)
                    
                    for pos in positions:
                        opening_plan[wall_idx].append(("window", pos))
        
        return opening_plan
    
    def create_realistic_house(self, house_id, plan_type="rectangle"):
        """
        Crée une maison complète avec proportions et ouvertures réalistes.
        """
        # Nettoyage de la scène
        self.clear_scene()
        
        # Génération du plan au sol
        floor_plan = self.generate_floor_plan(plan_type)
        
        # Paramètres variables pour cette maison
        base_wall_height = random.uniform(*self.height_range)
        wall_thickness = random.uniform(*self.thickness_range)
        
        # Calcul des hauteurs par mur (légère variation possible)
        wall_heights = []
        for _ in range(len(floor_plan)):
            height_variation = random.uniform(-0.1, 0.1)
            wall_heights.append(max(2.2, base_wall_height + height_variation))
        
        # Planification intelligente des ouvertures
        opening_plan = self.plan_house_openings(floor_plan, wall_heights)
        
        # Création des murs avec ouvertures
        wall_objects = []
        opening_objects = []
        
        for i in range(len(floor_plan)):
            start_point = floor_plan[i]
            end_point = floor_plan[(i + 1) % len(floor_plan)]
            wall_length = self.calculate_wall_length(start_point, end_point)
            wall_height = wall_heights[i]
            
            # Création du mur de base
            wall_bm = self.create_wall_mesh(start_point, end_point, wall_height, wall_thickness)
            
            # Ajout des ouvertures planifiées
            existing_openings = []
            opening_counter = 0
            
            if i in opening_plan:
                for opening_type, position in opening_plan[i]:
                    success, bounds, opening_mesh = self.add_realistic_opening(
                        wall_bm, wall_length, wall_height, opening_type, position, 
                        existing_openings, start_point, end_point, wall_thickness
                    )
                    
                    if success and bounds:
                        existing_openings.append(bounds)
                        
                        # Création de l'objet d'ouverture visible
                        if opening_mesh:
                            opening_mesh_data = bpy.data.meshes.new(
                                f"{opening_type.title()}_{house_id}_{i}_{opening_counter}"
                            )
                            opening_mesh.to_mesh(opening_mesh_data)
                            opening_mesh.free()
                            
                            opening_obj = bpy.data.objects.new(
                                f"{opening_type.title()}_{house_id}_{i}_{opening_counter}", 
                                opening_mesh_data
                            )
                            bpy.context.collection.objects.link(opening_obj)
                            
                            # Application du matériau d'ouverture (noir)
                            opening_obj.data.materials.append(self.opening_material)
                            opening_objects.append(opening_obj)
                            opening_counter += 1
            
            # Conversion du mur en objet Blender
            wall_mesh = bpy.data.meshes.new(f"Wall_{house_id}_{i}")
            wall_bm.to_mesh(wall_mesh)
            wall_bm.free()
            
            wall_obj = bpy.data.objects.new(f"Wall_{house_id}_{i}", wall_mesh)
            bpy.context.collection.objects.link(wall_obj)
            
            # Application du matériau mur (gris)
            wall_obj.data.materials.append(self.wall_material)
            wall_objects.append(wall_obj)
        
        print(f"Maison réaliste {house_id} créée : plan {plan_type}, "
              f"{sum(len(openings) for openings in opening_plan.values())} ouvertures, "
              f"{len(opening_objects)} objets d'ouvertures visibles")
        
        return wall_objects, opening_objects
    
    def generate_realistic_dataset(self, num_houses=50, output_dir="realistic_dataset"):
        """
        Génère un dataset complet de maisons architecturalement cohérentes.
        
        """
        plan_types = ["rectangle", "L_shape", "U_shape", "square"]
        
        # Création du dossier de sortie
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        for house_id in range(num_houses):
            # Sélection du type de plan avec pondération réaliste
            plan_weights = [0.5, 0.25, 0.15, 0.1]  # Rectangle plus fréquent
            plan_type = random.choices(plan_types, weights=plan_weights)[0]
            
            # Génération de la maison
            self.create_realistic_house(house_id, plan_type)
            
            # Sauvegarde
            filename = f"realistic_house_{house_id:03d}_{plan_type}.blend"
            filepath = os.path.join(output_dir, filename)
            bpy.ops.wm.save_as_mainfile(filepath=filepath)
            
            print(f"Sauvegardé: {filename}")

# Fonction principale d'utilisation
def main():
    """
    Fonction principale pour tester le générateur réaliste.
    """
    generator = RealisticHouseGenerator()
    generator.generate_realistic_dataset(num_houses=100, output_dir="/home/yani/Projets/IA/reconnaissance_maison/data/raw_blend")

# Exécution
if __name__ == "__main__":
    main()