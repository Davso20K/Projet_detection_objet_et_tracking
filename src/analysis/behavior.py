import json
import numpy as np
import os

def is_point_in_polygon(point, polygon):
    """
    Algorithme Ray Casting pour vérifier si un point est dans un polygone
    
    Args:
        point: (x, y)
        polygon: liste de (x, y)
    Returns:
        bool
    """
    x, y = point
    n = len(polygon)
    inside = False
    p1x, p1y = polygon[0]
    
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    
    return inside

def calculate_speed(track_data, fps=30):
    """
    Calcule la vitesse de déplacement des objets
    
    Args:
        track_data: dict {frame_idx: [objets]}
        fps: frames par seconde
    Returns:
        dict {object_id: vitesse_max_en_pixels_par_seconde}
    """
    obj_speeds = {}
    obj_positions = {}  # id -> [(frame, cx, cy), ...]
    
    # Collecter toutes les positions
    for frame_idx, objects in track_data.items():
        frame_idx = int(frame_idx)
        for obj in objects:
            oid = obj['id']
            bbox = obj['bbox']
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2
            
            if oid not in obj_positions:
                obj_positions[oid] = []
            obj_positions[oid].append((frame_idx, cx, cy))
    
    # Calculer les vitesses
    for oid, history in obj_positions.items():
        history.sort(key=lambda x: x[0])
        max_speed = 0
        
        for i in range(1, len(history)):
            f1, x1, y1 = history[i-1]
            f2, x2, y2 = history[i]
            
            dt = (f2 - f1) / fps
            if dt == 0:
                continue
            
            dist = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            speed = dist / dt  # pixels/seconde
            
            if speed > max_speed:
                max_speed = speed
        
        obj_speeds[oid] = max_speed
    
    return obj_speeds

def load_rois(config_path):
    """Charge les ROIs depuis le fichier de config"""
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return json.load(f)
    return {}

def check_roi_intrusion(track_data, video_name, config_path):
    """
    Vérifie si des objets entrent dans les zones d'intérêt (ROI)
    
    Args:
        track_data: dict {frame_idx: [objets]}
        video_name: nom de la vidéo
        config_path: chemin vers rois.json
    Returns:
        liste d'intrusions [{frame, object_id, zone, bbox}, ...]
    """
    rois = load_rois(config_path)
    
    if video_name not in rois:
        print(f"⚠️  Aucune ROI définie pour {video_name}")
        return []
    
    video_rois = rois[video_name].get("polygons", [])
    zone_name = rois[video_name].get("name", "Zone Restreinte")
    
    intrusions = []
    
    for frame_idx, objects in track_data.items():
        for obj in objects:
            bbox = obj['bbox']
            
            # Point de test : centre du bas de la boîte (pieds de la personne)
            cx = (bbox[0] + bbox[2]) / 2
            by = bbox[3]
            point = (cx, by)
            
            # Tester contre tous les polygones de cette caméra
            for poly in video_rois:
                if is_point_in_polygon(point, poly):
                    intrusions.append({
                        "frame": int(frame_idx),
                        "object_id": obj['id'],
                        "class": obj['class'],
                        "zone": zone_name,
                        "bbox": bbox
                    })
                    break  # Une seule alerte par objet par frame
    
    return intrusions

def analyze_behavior(track_data, video_name, config_path="config/rois.json", fps=30):
    """
    Analyse complète du comportement
    
    Args:
        track_data: dict {frame_idx: [objets]}
        video_name: nom de la vidéo
        config_path: chemin vers rois.json
        fps: frames par seconde
    Returns:
        dict avec speeds et intrusions
    """
    print(f"\n🔍 Analyse du comportement pour {video_name}")
    
    # 1. Calculer les vitesses
    speeds = calculate_speed(track_data, fps)
    print(f"   Vitesses calculées pour {len(speeds)} objets")
    
    # 2. Détecter les intrusions
    intrusions = check_roi_intrusion(track_data, video_name, config_path)
    print(f"   {len(intrusions)} intrusion(s) détectée(s)")
    
    return {
        "speeds": speeds,
        "intrusions": intrusions
    }

# Exemple d'utilisation
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python behavior.py <tracks.json>")
        sys.exit(1)
    
    tracks_file = sys.argv[1]
    video_name = os.path.basename(tracks_file).replace("_tracks.json", "")
    
    # Charger les données de tracking
    with open(tracks_file, 'r') as f:
        track_data = json.load(f)
    
    # Analyser
    results = analyze_behavior(track_data, video_name)
    
    # Afficher les résultats
    print(f"\n📊 Résultats pour {video_name}:")
    print(f"   Vitesses max:")
    for obj_id, speed in results['speeds'].items():
        print(f"      Objet #{obj_id}: {speed:.1f} px/s")
    
    if results['intrusions']:
        print(f"\n   ⚠️  Intrusions détectées:")
        for intrusion in results['intrusions']:
            print(f"      Frame {intrusion['frame']}: Objet #{intrusion['object_id']} ({intrusion['class']}) dans {intrusion['zone']}")