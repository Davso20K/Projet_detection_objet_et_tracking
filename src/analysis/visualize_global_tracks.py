import json
import os
from datetime import timedelta

def visualize_global_tracks(global_tracks_path="output/global_tracks.json"):
    """
    Affiche les trajectoires des objets à travers le réseau de caméras
    """
    if not os.path.exists(global_tracks_path):
        print(f"❌ Fichier non trouvé : {global_tracks_path}")
        return
    
    with open(global_tracks_path, 'r') as f:
        tracks = json.load(f)
    
    print(f"\n{'='*80}")
    print(f"🌐 TRAJECTOIRES GLOBALES - {len(tracks)} objets suivis")
    print(f"{'='*80}\n")
    
    # Séparer en deux catégories
    multi_cam = {}
    single_cam = {}
    
    for gid, data in tracks.items():
        if len(data['cameras']) > 1:
            multi_cam[gid] = data
        else:
            single_cam[gid] = data
    
    # ========================================================================
    # 1. OBJETS MULTI-CAMÉRAS (Les plus intéressants)
    # ========================================================================
    print(f"🔀 OBJETS DÉTECTÉS SUR PLUSIEURS CAMÉRAS ({len(multi_cam)})")
    print(f"{'-'*80}")
    
    if multi_cam:
        for gid, data in sorted(multi_cam.items(), key=lambda x: len(x[1]['cameras']), reverse=True):
            cls = data['class']
            num_cams = len(data['cameras'])
            
            print(f"\n📍 ID Global #{gid} - {cls.upper()} ({num_cams} caméras)")
            
            # Trier l'historique par temps
            history = sorted(data['history'], key=lambda x: x['start_time'])
            
            for i, segment in enumerate(history, 1):
                cam = segment['camera']
                local_id = segment['local_id']
                start = timedelta(seconds=int(segment['start_time']))
                end = timedelta(seconds=int(segment['end_time']))
                duration = segment['duration']
                
                arrow = "   └─→" if i == len(history) else "   ├─→"
                
                print(f"{arrow} {cam}")
                print(f"      • Local ID: #{local_id}")
                print(f"      • Temps: {start} → {end} (durée: {duration:.1f}s)")
    else:
        print("   Aucun objet détecté sur plusieurs caméras")
        print("   (Normal si les vidéos ne se chevauchent pas temporellement)\n")
    
    # ========================================================================
    # 2. STATISTIQUES PAR CAMÉRA
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"📊 STATISTIQUES PAR CAMÉRA")
    print(f"{'='*80}\n")
    
    camera_stats = {}
    
    for gid, data in tracks.items():
        for segment in data['history']:
            cam = segment['camera']
            if cam not in camera_stats:
                camera_stats[cam] = {'objects': set(), 'total_time': 0}
            
            camera_stats[cam]['objects'].add(gid)
            camera_stats[cam]['total_time'] += segment['duration']
    
    for cam in sorted(camera_stats.keys()):
        stats = camera_stats[cam]
        print(f"📹 {cam}")
        print(f"   • Objets uniques : {len(stats['objects'])}")
        print(f"   • Temps total : {stats['total_time']:.1f}s")
        print()
    
    # ========================================================================
    # 3. RÉPARTITION PAR CLASSE
    # ========================================================================
    print(f"{'='*80}")
    print(f"📈 RÉPARTITION PAR CLASSE D'OBJET")
    print(f"{'='*80}\n")
    
    class_counts = {}
    for data in tracks.values():
        cls = data['class']
        class_counts[cls] = class_counts.get(cls, 0) + 1
    
    for cls, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
        bar = '█' * min(count, 50)
        print(f"{cls:<15} {bar} {count}")
    
    # ========================================================================
    # 4. OBJETS SUSPECTS (Temps très long ou nombreuses caméras)
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"🔍 OBJETS SUSPECTS (Activité inhabituelle)")
    print(f"{'='*80}\n")
    
    suspects = []
    
    for gid, data in tracks.items():
        total_time = sum(s['duration'] for s in data['history'])
        num_cams = len(data['cameras'])
        
        # Critères de suspicion
        if total_time > 120 or num_cams >= 3:  # > 2 min ou 3+ caméras
            suspects.append({
                'id': gid,
                'class': data['class'],
                'time': total_time,
                'cameras': num_cams,
                'path': data['cameras']
            })
    
    if suspects:
        suspects.sort(key=lambda x: (x['cameras'], x['time']), reverse=True)
        
        for s in suspects:
            print(f"⚠️  ID #{s['id']} ({s['class']})")
            print(f"   • Durée totale : {s['time']:.1f}s")
            print(f"   • Nombre de caméras : {s['cameras']}")
            print(f"   • Parcours : {' → '.join(s['path'])}")
            print()
    else:
        print("   Aucune activité suspecte détectée\n")
    
    print(f"{'='*80}\n")

if __name__ == "__main__":
    import sys
    
    path = sys.argv[1] if len(sys.argv) > 1 else "output/global_tracks.json"
    visualize_global_tracks(path)