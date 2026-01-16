import json
import os
import glob
import numpy as np


# Configuration
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
TRACKING_DIR = os.path.join(PROJECT_ROOT, "output")  # ← CHANGÉ : les JSON sont dans output/
OUTPUT_FILE = os.path.join(PROJECT_ROOT, "output/global_tracks.json")

# Paramètres heuristiques
MAX_TIME_GAP_SECONDS = 30  # Temps max pour passer d'une caméra à l'autre
MIN_CONFIDENCE = 0.5

def load_tracks():
    """
    Charge tous les fichiers *_tracks.json depuis output/
    
    Returns:
        dict {camera_name: {frame_idx: [objets]}}
    """
    tracks = {}
    
    # Chercher récursivement dans output/
    pattern = os.path.join(TRACKING_DIR, "**/*_tracks.json")
    files = glob.glob(pattern, recursive=True)
    
    if not files:
        print(f"⚠️  Aucun fichier *_tracks.json trouvé dans {TRACKING_DIR}")
        return tracks
    
    print(f"📂 Chargement de {len(files)} fichiers de tracking...\n")
    
    for f in files:
        # Extraire le nom de la caméra depuis le chemin
        # Exemple : output/CAMERA_HALL/CAMERA_HALL_tracks.json → CAMERA_HALL
        cam_name = os.path.basename(os.path.dirname(f))
        
        try:
            with open(f, 'r') as json_f:
                data = json.load(json_f)
                # Convertir les clés en int
                tracks[cam_name] = {int(k): v for k, v in data.items()}
                
                total_objs = sum(len(objs) for objs in data.values())
                print(f"   ✅ {cam_name}: {len(data)} frames, {total_objs} détections")
        except Exception as e:
            print(f"   ❌ Erreur lors du chargement de {f}: {e}")
    
    return tracks

def generate_global_ids():
    """
    Génère des IDs globaux en reliant les trajectoires entre caméras
    
    Méthode heuristique simple :
    - Si un objet disparaît de la caméra A
    - Et qu'un objet de même classe apparaît dans la caméra B peu après
    - → Probablement le même objet
    
    Note: Une vraie ReID utiliserait des embeddings visuels
    """
    print(f"\n{'='*60}")
    print(f"🌐 SUIVI MULTI-CAMÉRAS (Re-Identification)")
    print(f"{'='*60}\n")
    
    local_tracks = load_tracks()
    
    if not local_tracks:
        print("\n❌ Aucune donnée de tracking trouvée.")
        print(f"   Vérifiez que vous avez bien exécuté track_video.py")
        return
    
    # FPS assumé (devrait idéalement venir des métadonnées)
    FPS = 30.0
    
    print(f"\n🔗 Création des segments de trajectoire...")
    
    # 1. Créer des segments de trajectoire pour chaque objet dans chaque caméra
    segments = []
    
    for cam, frames in local_tracks.items():
        # Grouper par ID d'objet
        obj_sightings = {}  # local_id -> {start_frame, end_frame, class}
        
        for frame_idx, objs in frames.items():
            for obj in objs:
                oid = obj['id']
                cls = obj['class']
                
                if oid not in obj_sightings:
                    obj_sightings[oid] = {
                        'start': frame_idx,
                        'end': frame_idx,
                        'class': cls
                    }
                else:
                    obj_sightings[oid]['end'] = max(obj_sightings[oid]['end'], frame_idx)
        
        # Créer un segment pour chaque objet
        for oid, data in obj_sightings.items():
            segments.append({
                "global_id": None,
                "cam": cam,
                "local_id": oid,
                "start_t": data['start'] / FPS,
                "end_t": data['end'] / FPS,
                "class": data['class']
            })
    
    print(f"   Segments créés : {len(segments)}")
    
    # 2. Trier par temps de début
    segments.sort(key=lambda x: x['start_t'])
    
    print(f"\n🔢 Attribution des IDs globaux...")
    
    # 3. Assigner des IDs globaux
    next_global_id = 1
    active_globals = []  # {id, last_seen_time, last_class, last_cam}

    for seg in segments:

        match_found = False
        
        # Chercher une correspondance avec un track global existant
        for g_track in reversed(active_globals):
            time_gap = seg['start_t'] - g_track['last_seen_time']
            
            # Conditions de correspondance :
            # 1. Temps écoulé positif et raisonnable
            # 2. Même classe d'objet
            # 3. Caméras différentes (sinon c'est le même track local)
            if (0 < time_gap < MAX_TIME_GAP_SECONDS and 
                g_track['last_class'] == seg['class'] and
                g_track['last_cam'] != seg['cam']):
                
                # Correspondance trouvée !
                seg['global_id'] = g_track['id']
                g_track['last_seen_time'] = seg['end_t']
                g_track['last_cam'] = seg['cam']
                match_found = True
                break
        
        if not match_found:
            # Créer un nouveau track global
            seg['global_id'] = next_global_id
            active_globals.append({
                'id': next_global_id,
                'last_seen_time': seg['end_t'],
                'last_class': seg['class'],
                'last_cam': seg['cam']
            })
            next_global_id += 1
    
    # 4. Construire le résultat final
    global_results = {}
    
    for seg in segments:
        gid = seg['global_id']
        
        if gid not in global_results:
            global_results[gid] = {
                "class": seg['class'],
                "cameras": [],
                "history": []
            }
        
        # Ajouter la caméra si pas déjà présente
        if seg['cam'] not in global_results[gid]['cameras']:
            global_results[gid]['cameras'].append(seg['cam'])
        
        global_results[gid]["history"].append({
            "camera": seg['cam'],
            "local_id": seg['local_id'],
            "start_time": seg['start_t'],
            "end_time": seg['end_t'],
            "duration": seg['end_t'] - seg['start_t']
        })
    
    # 5. Sauvegarder
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(global_results, f, indent=2)
    
    # 6. Statistiques
    print(f"\n{'='*60}")
    print(f"✅ RÉSULTATS")
    print(f"{'='*60}")
    print(f"📊 IDs globaux créés : {len(global_results)}")
    print(f"📁 Fichier de sortie : {OUTPUT_FILE}\n")
    
    # Objets qui ont traversé plusieurs caméras
    multi_cam = [gid for gid, data in global_results.items() if len(data['cameras']) > 1]
    
    if multi_cam:
        print(f"🔀 Objets détectés sur plusieurs caméras : {len(multi_cam)}")
        print(f"\n   Exemples de trajectoires multi-caméras :")
        
        for gid in multi_cam[:5]:  # Afficher les 5 premiers
            data = global_results[gid]
            path = " → ".join(data['cameras'])
            print(f"      ID #{gid} ({data['class']}): {path}")
    else:
        print(f"⚠️  Aucun objet détecté sur plusieurs caméras")
        print(f"   (Normal si les vidéos ne se chevauchent pas temporellement)")
    
    # Répartition par classe
    class_counts = {}
    for data in global_results.values():
        cls = data['class']
        class_counts[cls] = class_counts.get(cls, 0) + 1
    
    print(f"\n📈 Répartition par classe :")
    for cls, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"      {cls}: {count}")
    
    print(f"{'='*60}\n")

if __name__ == "__main__":
    generate_global_ids()
    