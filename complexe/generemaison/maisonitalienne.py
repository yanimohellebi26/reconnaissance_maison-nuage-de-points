import bpy
import bmesh
import random
import mathutils
from mathutils import Vector
import os
import math

class ItalianHouseGenerator:
    def __init__(self):
        # Configuration des dimensions réalistes pour l'architecture italienne
        self.wall_thickness = 0.35
        self.wall_cavity_thickness = 0.15
        self.external_wall_thickness = 0.10
        self.internal_wall_thickness = 0.10
        
        # Dimensions typiques des maisons italiennes (en mètres)
        self.width_range = (8.0, 15.0)
        self.depth_range = (10.0, 20.0)
        self.ground_floor_height = (3.0, 3.5)
        self.upper_floor_height = (2.8, 3.2)
        
        # Configuration des ouvertures italiennes
        self.door_width_range = (0.9, 1.2)
        self.door_height_range = (2.1, 2.4)
        self.window_width_range = (1.0, 2.2)
        self.window_height_range = (1.4, 1.8)
        self.window_base_height_range = (0.9, 1.1)
        
        # Configuration des toits italiens
        self.roof_pitch_range = (25, 35)
        self.roof_overhang_range = (0.4, 0.8)
        self.tile_overlap = 0.05
        
        # Contraintes architecturales italiennes
        self.min_wall_length_for_opening = 2.0
        self.min_distance_between_openings = 0.8
        self.min_wall_section = 0.6
        self.max_opening_ratio = 0.5
        
        # Probabilités d'éléments architecturaux
        self.two_story_probability = 0.7
        self.roof_tile_probability = 0.9
        self.max_doors_per_house = 2
        self.max_windows_per_wall = 2
        
        self.setup_materials()
    
    def setup_materials(self):
        """
        Création des matériaux pour l'architecture italienne.
        """
        # Matériau mur extérieur - couleur terre cuite/ocre
        self.exterior_wall_material = bpy.data.materials.new(name="Exterior_Wall_Italian")
        self.exterior_wall_material.use_nodes = True
        self.exterior_wall_material.node_tree.nodes.clear()
        
        output_node = self.exterior_wall_material.node_tree.nodes.new(type='ShaderNodeOutputMaterial')
        diffuse_node = self.exterior_wall_material.node_tree.nodes.new(type='ShaderNodeBsdfDiffuse')
        diffuse_node.inputs['Color'].default_value = (0.8, 0.65, 0.4, 1.0)
        
        self.exterior_wall_material.node_tree.links.new(diffuse_node.outputs['BSDF'], output_node.inputs['Surface'])
        
        # Matériau mur intérieur - blanc cassé
        self.interior_wall_material = bpy.data.materials.new(name="Interior_Wall_Italian")
        self.interior_wall_material.use_nodes = True
        self.interior_wall_material.node_tree.nodes.clear()
        
        output_node = self.interior_wall_material.node_tree.nodes.new(type='ShaderNodeOutputMaterial')
        diffuse_node = self.interior_wall_material.node_tree.nodes.new(type='ShaderNodeBsdfDiffuse')
        diffuse_node.inputs['Color'].default_value = (0.95, 0.93, 0.9, 1.0)
        
        self.interior_wall_material.node_tree.links.new(diffuse_node.outputs['BSDF'], output_node.inputs['Surface'])
        
        # Matériau toit - tuiles rouges italiennes
        self.roof_material = bpy.data.materials.new(name="Italian_Roof_Tiles")
        self.roof_material.use_nodes = True
        self.roof_material.node_tree.nodes.clear()
        
        output_node = self.roof_material.node_tree.nodes.new(type='ShaderNodeOutputMaterial')
        diffuse_node = self.roof_material.node_tree.nodes.new(type='ShaderNodeBsdfDiffuse')
        diffuse_node.inputs['Color'].default_value = (0.7, 0.25, 0.15, 1.0)
        
        self.roof_material.node_tree.links.new(diffuse_node.outputs['BSDF'], output_node.inputs['Surface'])
        
        # Matériau portes - brun foncé (bois)
        self.door_material = bpy.data.materials.new(name="Italian_Door")
        self.door_material.use_nodes = True
        self.door_material.node_tree.nodes.clear()
        
        output_node = self.door_material.node_tree.nodes.new(type='ShaderNodeOutputMaterial')
        diffuse_node = self.door_material.node_tree.nodes.new(type='ShaderNodeBsdfDiffuse')
        diffuse_node.inputs['Color'].default_value = (0.3, 0.2, 0.1, 1.0)
        
        self.door_material.node_tree.links.new(diffuse_node.outputs['BSDF'], output_node.inputs['Surface'])
        
        # Matériau fenêtres - bleu clair (verre/volets)
        self.window_material = bpy.data.materials.new(name="Italian_Window")
        self.window_material.use_nodes = True
        self.window_material.node_tree.nodes.clear()
        
        output_node = self.window_material.node_tree.nodes.new(type='ShaderNodeOutputMaterial')
        diffuse_node = self.window_material.node_tree.nodes.new(type='ShaderNodeBsdfDiffuse')
        diffuse_node.inputs['Color'].default_value = (0.5, 0.7, 0.9, 1.0)
        
        self.window_material.node_tree.links.new(diffuse_node.outputs['BSDF'], output_node.inputs['Surface'])
    
    def clear_scene(self):
        """
        Nettoie la scène Blender et configure l'affichage.
        """
        bpy.ops.object.select_all(action='DESELECT')
        for obj in bpy.context.scene.objects:
            if obj.type == 'MESH':
                obj.select_set(True)
        bpy.ops.object.delete()
        
        # Configuration de la viewport pour afficher les matériaux
        for area in bpy.context.screen.areas:
            if area.type == 'VIEW_3D':
                for space in area.spaces:
                    if space.type == 'VIEW_3D':
                        space.shading.type = 'MATERIAL'
                        space.shading.use_scene_lights = True
                        space.shading.use_scene_world = True
                        break
    
    def generate_italian_floor_plan(self, plan_type="villa"):
        """
        Génère un plan de maison italien selon le type spécifié.
        """
        width = random.uniform(*self.width_range)
        depth = random.uniform(*self.depth_range)
        
        if plan_type == "villa":
            # Villa avec cour intérieure partielle
            courtyard_width = width * random.uniform(0.3, 0.5)
            courtyard_depth = depth * random.uniform(0.4, 0.6)
            courtyard_offset_x = width * random.uniform(0.2, 0.4)
            courtyard_offset_y = depth * random.uniform(0.2, 0.4)
            
            points = [
                (0, 0),
                (width, 0),
                (width, depth),
                (0, depth),
                (0, courtyard_offset_y + courtyard_depth),
                (courtyard_offset_x, courtyard_offset_y + courtyard_depth),
                (courtyard_offset_x, courtyard_offset_y),
                (courtyard_offset_x + courtyard_width, courtyard_offset_y),
                (courtyard_offset_x + courtyard_width, courtyard_offset_y + courtyard_depth),
                (width, courtyard_offset_y + courtyard_depth)
            ]
        
        elif plan_type == "townhouse":
            # Maison de ville étroite et profonde
            width = random.uniform(6.0, 10.0)
            depth = random.uniform(15.0, 25.0)
            
            points = [
                (0, 0),
                (width, 0),
                (width, depth),
                (0, depth)
            ]
        
        elif plan_type == "farmhouse":
            # Ferme avec extensions
            main_width = width * 0.6
            extension_width = width * 0.4
            extension_depth = depth * 0.7
            
            points = [
                (0, 0),
                (main_width, 0),
                (main_width, extension_depth),
                (width, extension_depth),
                (width, depth),
                (0, depth)
            ]
        
        else:  # palazzo - plan rectangulaire imposant
            width = random.uniform(12.0, 18.0)
            depth = random.uniform(12.0, 18.0)
            
            points = [
                (0, 0),
                (width, 0),
                (width, depth),
                (0, depth)
            ]
        
        return points, plan_type
    
    def create_hollow_wall_system(self, start_point, end_point, height, wall_thickness, cavity_thickness):
        """
        Création de mur creux avec mur extérieur et intérieur séparés.
        """
        # Calcul des vecteurs directionnels
        direction = Vector((end_point[0] - start_point[0], end_point[1] - start_point[1], 0))
        direction.normalize()
        perpendicular = Vector((-direction.y, direction.x, 0))
        
        # Épaisseurs des différentes couches
        ext_thickness = self.external_wall_thickness
        int_thickness = self.internal_wall_thickness
        
        # Positions des murs extérieur et intérieur
        ext_offset = perpendicular * (wall_thickness / 2)
        int_offset = perpendicular * (wall_thickness / 2 - ext_thickness - cavity_thickness)
        
        # Création du mur extérieur
        ext_wall_points = [
            Vector((start_point[0], start_point[1], start_point[2])) + ext_offset,
            Vector((start_point[0], start_point[1], start_point[2])) + ext_offset - perpendicular * ext_thickness,
            Vector((end_point[0], end_point[1], end_point[2])) + ext_offset - perpendicular * ext_thickness,
            Vector((end_point[0], end_point[1], end_point[2])) + ext_offset
        ]
        
        # Création du mur intérieur
        int_wall_points = [
            Vector((start_point[0], start_point[1], start_point[2])) + int_offset,
            Vector((start_point[0], start_point[1], start_point[2])) + int_offset - perpendicular * int_thickness,
            Vector((end_point[0], end_point[1], end_point[2])) + int_offset - perpendicular * int_thickness,
            Vector((end_point[0], end_point[1], end_point[2])) + int_offset
        ]
        
        # Création des bmesh pour les deux murs
        ext_bm = bmesh.new()
        int_bm = bmesh.new()
        
        # Construction du mur extérieur
        ext_base_verts = [ext_bm.verts.new(point) for point in ext_wall_points]
        ext_top_verts = [ext_bm.verts.new(point + Vector((0, 0, height))) for point in ext_wall_points]
        
        ext_bm.faces.new(ext_base_verts)
        ext_bm.faces.new(ext_top_verts[::-1])
        for i in range(4):
            next_i = (i + 1) % 4
            ext_bm.faces.new([ext_base_verts[i], ext_base_verts[next_i], ext_top_verts[next_i], ext_top_verts[i]])
        
        # Construction du mur intérieur
        int_base_verts = [int_bm.verts.new(point) for point in int_wall_points]
        int_top_verts = [int_bm.verts.new(point + Vector((0, 0, height))) for point in int_wall_points]
        
        int_bm.faces.new(int_base_verts)
        int_bm.faces.new(int_top_verts[::-1])
        for i in range(4):
            next_i = (i + 1) % 4
            int_bm.faces.new([int_base_verts[i], int_base_verts[next_i], int_top_verts[next_i], int_top_verts[i]])
        
        ext_bm.normal_update()
        int_bm.normal_update()
        
        return ext_bm, int_bm
    
    def create_italian_roof(self, floor_plan, total_wall_height, roof_type="pitched"):
        """
        Crée un toit italien réaliste avec pente typique.
        """
        roof_bm = bmesh.new()
        
        # Calcul des dimensions du bâtiment
        min_x = min(point[0] for point in floor_plan)
        max_x = max(point[0] for point in floor_plan)
        min_y = min(point[1] for point in floor_plan)
        max_y = max(point[1] for point in floor_plan)
        
        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2
        
        width = max_x - min_x
        depth = max_y - min_y
        
        # Calcul de la pente du toit
        roof_pitch = math.radians(random.uniform(*self.roof_pitch_range))
        roof_overhang = random.uniform(*self.roof_overhang_range)
        
        if roof_type == "pitched":
            # Toit à deux pentes - le faîte est orienté selon la plus grande dimension
            if width > depth:
                # Faîte parallèle à la largeur (direction X)
                ridge_height = (depth / 2) * math.tan(roof_pitch)
                
                # Points du faîte
                ridge_start = Vector((min_x - roof_overhang, center_y, total_wall_height + ridge_height))
                ridge_end = Vector((max_x + roof_overhang, center_y, total_wall_height + ridge_height))
                
                # Points de base du toit
                roof_base_points = [
                    Vector((min_x - roof_overhang, min_y - roof_overhang, total_wall_height)),
                    Vector((max_x + roof_overhang, min_y - roof_overhang, total_wall_height)),
                    Vector((max_x + roof_overhang, max_y + roof_overhang, total_wall_height)),
                    Vector((min_x - roof_overhang, max_y + roof_overhang, total_wall_height))
                ]
                
                # Création des vertices
                base_verts = [roof_bm.verts.new(point) for point in roof_base_points]
                ridge_verts = [roof_bm.verts.new(ridge_start), roof_bm.verts.new(ridge_end)]
                
                # Faces du toit
                roof_bm.faces.new([base_verts[0], base_verts[1], ridge_verts[1], ridge_verts[0]])
                roof_bm.faces.new([ridge_verts[0], ridge_verts[1], base_verts[2], base_verts[3]])
                roof_bm.faces.new([base_verts[0], ridge_verts[0], base_verts[3]])
                roof_bm.faces.new([ridge_verts[1], base_verts[1], base_verts[2]])
                
            else:
                # Faîte parallèle à la profondeur (direction Y)
                ridge_height = (width / 2) * math.tan(roof_pitch)
                
                # Points du faîte
                ridge_start = Vector((center_x, min_y - roof_overhang, total_wall_height + ridge_height))
                ridge_end = Vector((center_x, max_y + roof_overhang, total_wall_height + ridge_height))
                
                # Points de base du toit
                roof_base_points = [
                    Vector((min_x - roof_overhang, min_y - roof_overhang, total_wall_height)),
                    Vector((max_x + roof_overhang, min_y - roof_overhang, total_wall_height)),
                    Vector((max_x + roof_overhang, max_y + roof_overhang, total_wall_height)),
                    Vector((min_x - roof_overhang, max_y + roof_overhang, total_wall_height))
                ]
                
                # Création des vertices
                base_verts = [roof_bm.verts.new(point) for point in roof_base_points]
                ridge_verts = [roof_bm.verts.new(ridge_start), roof_bm.verts.new(ridge_end)]
                
                # Faces du toit
                roof_bm.faces.new([base_verts[0], ridge_verts[0], ridge_verts[1], base_verts[3]])
                roof_bm.faces.new([ridge_verts[0], base_verts[1], base_verts[2], ridge_verts[1]])
                roof_bm.faces.new([base_verts[0], base_verts[1], ridge_verts[0]])
                roof_bm.faces.new([ridge_verts[1], base_verts[2], base_verts[3]])
        
        roof_bm.normal_update()
        return roof_bm
    
    def plan_house_openings(self, floor_plan, wall_heights, floor_number=0):
        """
        Planifie les ouvertures de manière réaliste selon l'architecture italienne.
        """
        opening_plan = {}
        total_doors = 0
        
        # Calcul des longueurs de mur
        wall_lengths = []
        for i in range(len(floor_plan)):
            start = floor_plan[i]
            end = floor_plan[(i + 1) % len(floor_plan)]
            length = math.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
            wall_lengths.append(length)
        
        # Garantir au moins une porte par maison (seulement au rez-de-chaussée)
        if floor_number == 0:
            # Trouver le mur le plus long pour la porte principale
            longest_wall_idx = wall_lengths.index(max(wall_lengths))
            if wall_lengths[longest_wall_idx] >= self.min_wall_length_for_opening:
                opening_plan[longest_wall_idx] = [("door", 0.5)]
                total_doors += 1
            
            # Possibilité d'une porte secondaire sur un autre mur long
            wall_indices_by_length = sorted(range(len(wall_lengths)), 
                                          key=lambda i: wall_lengths[i], reverse=True)
            
            for wall_idx in wall_indices_by_length[1:]:
                if (total_doors < self.max_doors_per_house and 
                    wall_lengths[wall_idx] >= self.min_wall_length_for_opening * 1.5 and
                    random.random() < 0.3):
                    
                    if wall_idx not in opening_plan:
                        opening_plan[wall_idx] = []
                    
                    door_position = random.uniform(0.3, 0.7)
                    opening_plan[wall_idx].append(("door", door_position))
                    total_doors += 1
                    break
        
        # Ajout des fenêtres avec espacement correct
        for wall_idx, length in enumerate(wall_lengths):
            if length >= self.min_wall_length_for_opening:
                if wall_idx not in opening_plan:
                    opening_plan[wall_idx] = []
                
                # Calcul de l'espace disponible après les portes existantes
                existing_openings = opening_plan[wall_idx]
                
                # Calcul du nombre maximum de fenêtres selon la longueur disponible
                used_space = 0
                for opening_type, pos in existing_openings:
                    if opening_type == "door":
                        used_space += random.uniform(*self.door_width_range)
                    else:
                        used_space += random.uniform(*self.window_width_range)
                
                available_length = length - used_space - (2 * self.min_wall_section)
                
                if available_length > 0:
                    # Calcul du nombre de fenêtres possibles
                    avg_window_width = sum(self.window_width_range) / 2
                    max_windows_by_space = int(available_length / (avg_window_width + self.min_distance_between_openings))
                    max_windows = min(self.max_windows_per_wall, max_windows_by_space)
                    
                    if max_windows > 0:
                        num_windows = random.randint(1, max_windows)
                        
                        # Génération des positions des fenêtres en évitant les conflits
                        window_positions = self.generate_non_conflicting_positions(
                            num_windows, existing_openings, length
                        )
                        
                        for pos in window_positions:
                            opening_plan[wall_idx].append(("window", pos))
        
        return opening_plan
    
    def generate_non_conflicting_positions(self, num_windows, existing_openings, wall_length):
        """
        Génère des positions pour les fenêtres sans conflit avec les ouvertures existantes.
        """
        positions = []
        max_attempts = 50
        
        for _ in range(num_windows):
            for attempt in range(max_attempts):
                pos = random.uniform(0.15, 0.85)
                
                conflict = False
                for existing_type, existing_pos in existing_openings:
                    if existing_type == "door":
                        existing_width = sum(self.door_width_range) / 2
                    else:
                        existing_width = sum(self.window_width_range) / 2
                    
                    new_width = sum(self.window_width_range) / 2
                    
                    existing_half_width = (existing_width / wall_length) / 2
                    new_half_width = (new_width / wall_length) / 2
                    min_distance_ratio = self.min_distance_between_openings / wall_length
                    
                    if (pos - new_half_width < existing_pos + existing_half_width + min_distance_ratio and
                        pos + new_half_width > existing_pos - existing_half_width - min_distance_ratio):
                        conflict = True
                        break
                
                for existing_pos in positions:
                    new_half_width = (sum(self.window_width_range) / 2 / wall_length) / 2
                    min_distance_ratio = self.min_distance_between_openings / wall_length
                    
                    if (pos - new_half_width < existing_pos + new_half_width + min_distance_ratio and
                        pos + new_half_width > existing_pos - new_half_width - min_distance_ratio):
                        conflict = True
                        break
                
                if not conflict:
                    positions.append(pos)
                    break
        
        return positions
    
    def create_opening_object(self, opening_type, width, height, base_height, position, 
                             wall_start, wall_end, wall_height, house_id, wall_idx, opening_idx):
        """
        Crée un objet physique pour représenter une porte ou fenêtre.
        """
        # Calcul de la position 3D de l'ouverture
        direction = Vector((wall_end[0] - wall_start[0], wall_end[1] - wall_start[1], 0))
        wall_length = direction.length
        direction.normalize()
        
        opening_center = Vector(wall_start) + direction * (wall_length * position)
        opening_center.z = wall_start[2] + base_height + height / 2
        
        bm = bmesh.new()
        
        depth = 0.08
        
        half_width = width / 2
        half_height = height / 2
        
        perpendicular = Vector((-direction.y, direction.x, 0))
        
        base_corners = [
            opening_center + direction * (-half_width) + Vector((0, 0, -half_height)),
            opening_center + direction * (half_width) + Vector((0, 0, -half_height)),
            opening_center + direction * (half_width) + Vector((0, 0, half_height)),
            opening_center + direction * (-half_width) + Vector((0, 0, half_height))
        ]
        
        base_verts = [bm.verts.new(corner) for corner in base_corners]
        
        extruded_corners = [corner + perpendicular * depth for corner in base_corners]
        extruded_verts = [bm.verts.new(corner) for corner in extruded_corners]
        
        # Faces
        bm.faces.new(base_verts)
        bm.faces.new(extruded_verts[::-1])
        
        for i in range(4):
            next_i = (i + 1) % 4
            bm.faces.new([base_verts[i], base_verts[next_i], extruded_verts[next_i], extruded_verts[i]])
        
        bm.normal_update()
        
        mesh_name = f"{opening_type.capitalize()}_{house_id}_{wall_idx}_{opening_idx}"
        mesh = bpy.data.meshes.new(mesh_name)
        bm.to_mesh(mesh)
        bm.free()
        
        obj = bpy.data.objects.new(mesh_name, mesh)
        bpy.context.collection.objects.link(obj)
        
        if opening_type == "door":
            obj.data.materials.append(self.door_material)
        elif opening_type == "window":
            obj.data.materials.append(self.window_material)
        
        return obj
    
    def add_italian_opening(self, ext_wall_bm, int_wall_bm, wall_length, wall_height, 
                           opening_type, position_ratio):
        """
        Ajoute une ouverture dans les murs extérieur et intérieur.
        """
        if opening_type == "door":
            width = random.uniform(*self.door_width_range)
            height = random.uniform(*self.door_height_range)
            base_height = 0.0
        else:
            width = random.uniform(*self.window_width_range)
            height = random.uniform(*self.window_height_range)
            base_height = random.uniform(*self.window_base_height_range)
        
        if width > wall_length * 0.8:
            width = wall_length * 0.8
        if base_height + height > wall_height * 0.9:
            height = wall_height * 0.9 - base_height
        
        self.create_opening_in_wall(ext_wall_bm, width, height, base_height, position_ratio)
        self.create_opening_in_wall(int_wall_bm, width, height, base_height, position_ratio)
        
        return width, height, base_height
    
    def create_opening_in_wall(self, wall_bm, width, height, base_height, position_ratio):
        """
        Crée une ouverture dans un mur spécifique.
        """
        if not wall_bm.faces:
            return
        
        vertical_faces = []
        for face in wall_bm.faces:
            normal = face.normal
            if abs(normal.z) < 0.1:
                vertical_faces.append(face)
        
        if not vertical_faces:
            return
        
        main_face = max(vertical_faces, key=lambda f: f.calc_area())
        face_verts = list(main_face.verts)
        
        if len(face_verts) < 4:
            return
        
        sorted_verts = sorted(face_verts, key=lambda v: (v.co.z, v.co.x + v.co.y))
        
        bottom_verts = sorted_verts[:2]
        top_verts = sorted_verts[2:]
        
        bottom_verts = sorted(bottom_verts, key=lambda v: v.co.x + v.co.y)
        top_verts = sorted(top_verts, key=lambda v: v.co.x + v.co.y)
        
        bottom_left = bottom_verts[0].co
        bottom_right = bottom_verts[1].co
        top_left = top_verts[0].co
        top_right = top_verts[1].co
        
        horizontal_vec = bottom_right - bottom_left
        vertical_vec = top_left - bottom_left
        
        if horizontal_vec.length < 0.1 or vertical_vec.length < 0.1:
            return
        
        width_ratio = width / horizontal_vec.length
        height_ratio = height / vertical_vec.length
        base_ratio = base_height / vertical_vec.length
        
        opening_start_ratio = position_ratio - width_ratio / 2
        opening_end_ratio = position_ratio + width_ratio / 2
        
        opening_start_ratio = max(0.05, opening_start_ratio)
        opening_end_ratio = min(0.95, opening_end_ratio)
        
        if opening_end_ratio - opening_start_ratio < width_ratio * 0.8:
            center = (opening_start_ratio + opening_end_ratio) / 2
            half_width = (width_ratio * 0.8) / 2
            opening_start_ratio = center - half_width
            opening_end_ratio = center + half_width
        
        opening_corners = [
            bottom_left + horizontal_vec * opening_start_ratio + vertical_vec * base_ratio,
            bottom_left + horizontal_vec * opening_end_ratio + vertical_vec * base_ratio,
            bottom_left + horizontal_vec * opening_end_ratio + vertical_vec * (base_ratio + height_ratio),
            bottom_left + horizontal_vec * opening_start_ratio + vertical_vec * (base_ratio + height_ratio)
        ]
        
        opening_verts = [wall_bm.verts.new(corner) for corner in opening_corners]
        
        wall_bm.faces.remove(main_face)
        
        try:
            original_verts = [
                next(v for v in face_verts if (v.co - bottom_left).length < 0.01),
                next(v for v in face_verts if (v.co - bottom_right).length < 0.01), 
                next(v for v in face_verts if (v.co - top_right).length < 0.01),
                next(v for v in face_verts if (v.co - top_left).length < 0.01)
            ]
            
            # Face inférieure
            if base_ratio > 0.05:
                wall_bm.faces.new([
                    original_verts[0], original_verts[1],
                    opening_verts[1], opening_verts[0]
                ])
            
            # Face supérieure
            if base_ratio + height_ratio < 0.95:
                wall_bm.faces.new([
                    opening_verts[2], opening_verts[3],
                    original_verts[3], original_verts[2]
                ])
            
            # Face gauche
            if opening_start_ratio > 0.05:
                wall_bm.faces.new([
                    original_verts[0], opening_verts[0],
                    opening_verts[3], original_verts[3]
                ])
            
            # Face droite
            if opening_end_ratio < 0.95:
                wall_bm.faces.new([
                    opening_verts[1], original_verts[1],
                    original_verts[2], opening_verts[2]
                ])
        
        except Exception as e:
            try:
                wall_bm.faces.new(face_verts)
            except:
                pass
        
        wall_bm.normal_update()
        wall_bm.faces.ensure_lookup_table()
    
    def create_italian_house(self, house_id, plan_type="villa"):
        """
        Crée une maison italienne complète avec tous les éléments architecturaux.
        """
        self.clear_scene()
        
        floor_plan, actual_plan_type = self.generate_italian_floor_plan(plan_type)
        
        num_floors = 2 if random.random() < self.two_story_probability else 1
        
        ground_floor_height = random.uniform(*self.ground_floor_height)
        upper_floor_height = random.uniform(*self.upper_floor_height) if num_floors > 1 else 0
        
        house_objects = {
            'exterior_walls': [],
            'interior_walls': [],
            'doors': [],
            'windows': [],
            'roof': []
        }
        
        for floor in range(num_floors):
            floor_height = ground_floor_height if floor == 0 else upper_floor_height
            floor_base_z = ground_floor_height * floor
            
            wall_heights = [floor_height] * len(floor_plan)
            
            opening_plan = self.plan_house_openings(floor_plan, wall_heights, floor)
            
            for i in range(len(floor_plan)):
                start_point = floor_plan[i]
                end_point = floor_plan[(i + 1) % len(floor_plan)]
                
                start_3d = (start_point[0], start_point[1], floor_base_z)
                end_3d = (end_point[0], end_point[1], floor_base_z)
                
                ext_wall_bm, int_wall_bm = self.create_hollow_wall_system(
                    start_3d, end_3d, floor_height, 
                    self.wall_thickness, self.wall_cavity_thickness
                )
                
                if i in opening_plan:
                    wall_length = math.sqrt((end_point[0] - start_point[0])**2 + (end_point[1] - start_point[1])**2)
                    
                    opening_idx = 0
                    for opening_type, position in opening_plan[i]:
                        width, height, base_height = self.add_italian_opening(
                            ext_wall_bm, int_wall_bm, wall_length, 
                            floor_height, opening_type, position
                        )
                        
                        opening_obj = self.create_opening_object(
                            opening_type, width, height, base_height, position,
                            start_3d, end_3d, floor_height, house_id, i, opening_idx
                        )
                        
                        if opening_type == "door":
                            house_objects['doors'].append(opening_obj)
                        elif opening_type == "window":
                            house_objects['windows'].append(opening_obj)
                        
                        opening_idx += 1
                
                ext_wall_mesh = bpy.data.meshes.new(f"ExtWall_{house_id}_{floor}_{i}")
                ext_wall_bm.to_mesh(ext_wall_mesh)
                ext_wall_bm.free()
                
                ext_wall_obj = bpy.data.objects.new(f"ExtWall_{house_id}_{floor}_{i}", ext_wall_mesh)
                bpy.context.collection.objects.link(ext_wall_obj)
                ext_wall_obj.data.materials.append(self.exterior_wall_material)
                house_objects['exterior_walls'].append(ext_wall_obj)
                
                int_wall_mesh = bpy.data.meshes.new(f"IntWall_{house_id}_{floor}_{i}")
                int_wall_bm.to_mesh(int_wall_mesh)
                int_wall_bm.free()
                
                int_wall_obj = bpy.data.objects.new(f"IntWall_{house_id}_{floor}_{i}", int_wall_mesh)
                bpy.context.collection.objects.link(int_wall_obj)
                int_wall_obj.data.materials.append(self.interior_wall_material)
                house_objects['interior_walls'].append(int_wall_obj)
        
        total_height = ground_floor_height + upper_floor_height
        roof_bm = self.create_italian_roof(floor_plan, total_height, "pitched")
        
        roof_mesh = bpy.data.meshes.new(f"Roof_{house_id}")
        roof_bm.to_mesh(roof_mesh)
        roof_bm.free()
        
        roof_obj = bpy.data.objects.new(f"Roof_{house_id}", roof_mesh)
        bpy.context.collection.objects.link(roof_obj)
        roof_obj.data.materials.append(self.roof_material)
        house_objects['roof'].append(roof_obj)
        
        print(f"Maison {house_id} créée - Type: {actual_plan_type}, Étages: {num_floors}")
        print(f"  Murs ext: {len(house_objects['exterior_walls'])}, Murs int: {len(house_objects['interior_walls'])}")
        print(f"  Portes: {len(house_objects['doors'])}, Fenêtres: {len(house_objects['windows'])}, Toit: {len(house_objects['roof'])}")
        
        return house_objects
    
    def generate_italian_neighborhood(self, num_houses=30, output_dir="italian_houses_dataset"):
        """
        Génère un quartier complet de maisons italiennes.
        """
        plan_types = ["villa", "townhouse", "farmhouse", "palazzo"]
        plan_weights = [0.4, 0.35, 0.15, 0.1]
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        total_stats = {
            'exterior_walls': 0,
            'interior_walls': 0,
            'doors': 0,
            'windows': 0,
            'roof': 0
        }
        
        for house_id in range(num_houses):
            plan_type = random.choices(plan_types, weights=plan_weights)[0]
            
            house_objects = self.create_italian_house(house_id, plan_type)
            
            for category, objects in house_objects.items():
                total_stats[category] += len(objects)
            
            total_objects = sum(len(objects) for objects in house_objects.values())
            
            filename = f"italian_house_{house_id:03d}_{plan_type}.blend"
            filepath = os.path.join(output_dir, filename)
            bpy.ops.wm.save_as_mainfile(filepath=filepath)
            
            print(f"Maison {house_id} sauvegardée: {filename} ({total_objects} objets)")
            
            metadata = {
                'house_id': house_id,
                'plan_type': plan_type,
                'num_floors': len([obj for obj in house_objects['exterior_walls'] if '1_' in obj.name]) + 1,
                'object_counts': {k: len(v) for k, v in house_objects.items()},
                'total_objects': total_objects
            }
            
            metadata_file = os.path.join(output_dir, f"metadata_{house_id:03d}.txt")
            with open(metadata_file, 'w') as f:
                for key, value in metadata.items():
                    f.write(f"{key}: {value}\n")
        
        print(f"\nDataset terminé: {num_houses} maisons dans {output_dir}")
        print(f"Statistiques globales:")
        for category, count in total_stats.items():
            print(f"  {category}: {count} objets")
        
        total_objects = sum(total_stats.values())
        print(f"Total: {total_objects} objets en 5 classes")

def main():
    """
    Fonction principale pour générer un dataset de maisons italiennes.
    """
    print("Générateur de maisons italiennes")
    
    generator = ItalianHouseGenerator()
    num_houses = 50
    output_directory = "/home/yani/Projets/IA/reconnaissance_maison/complexe/data/italian_houses"
    
    generator.generate_italian_neighborhood(
        num_houses=num_houses,
        output_dir=output_directory
    )
    
    print(f"\nGénération terminée!")
    print(f"Fichiers dans: {output_directory}")

if __name__ == "__main__":
    main()