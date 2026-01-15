import cv2
import os
import json
import torch
from ultralytics import YOLO
from tqdm import tqdm

def track_video_smart(video_path, output_dir="output", detection_stride=3, full_video=True):
    """
    Stratégie intelligente :
    1. Détecte sur 1 frame sur N (rapide)
    2. Interpole les frames intermédiaires
    3. Génère une vidéo COMPLÈTE avec annotations
    
    Args:
        video_path: Vidéo à traiter
        output_dir: Dossier de sortie
        detection_stride: Détecter 1 frame sur N (3 = 3x plus rapide)
        full_video: Si True, génère vidéo complète (même durée que l'entrée)
    """
    model = YOLO("yolov8n.pt")
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*60}")
    print(f"📹 {video_name}")
    print(f"🖥️  Device : {device}")
    print(f"⚡ Détection : 1 frame sur {detection_stride}")
    print(f"🎥 Vidéo complète : {'Oui' if full_video else 'Non'}")
    print(f"{'='*60}\n")
    
    # Analyser la vidéo
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    print(f"📊 Frames : {total_frames} | FPS : {fps} | Résolution : {width}x{height}\n")
    
    # ÉTAPE 1 : Détection rapide (seulement certaines frames)
    print("🔍 Phase 1 : Détection (rapide)...")
    results = model.track(
        source=video_path,
        persist=True,
        classes=[0, 24, 26, 28, 67],  # person, bags, phone
        tracker="bytetrack.yaml",
        stream=True,
        save=False,  # On ne laisse pas YOLOv8 créer la vidéo
        vid_stride=detection_stride,
        device=device,
        verbose=False
    )
    
    # Collecter les détections
    detections = {}  # {frame_idx: [objets]}
    
    for i, r in enumerate(tqdm(results, desc="Détection", unit="frame")):
        frame_idx = i * detection_stride
        if r.boxes and r.boxes.id is not None:
            ids = r.boxes.id.cpu().numpy().astype(int)
            boxes = r.boxes.xyxy.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
            
            detections[frame_idx] = []
            for obj_id, box, cls, conf in zip(ids, boxes, clss, confs):
                detections[frame_idx].append({
                    'id': int(obj_id),
                    'class': model.names[cls],
                    'confidence': float(conf),
                    'bbox': box.tolist()
                })
    
    # Sauvegarder le JSON
    output_subdir = os.path.join(output_dir, video_name)
    os.makedirs(output_subdir, exist_ok=True)
    json_path = os.path.join(output_subdir, f"{video_name}_tracks.json")
    
    with open(json_path, 'w') as f:
        json.dump(detections, f, indent=2)
    
    print(f"✅ Détections sauvegardées : {json_path}")
    
    # ÉTAPE 2 : Générer vidéo complète (si demandé)
    if full_video:
        print(f"\n🎬 Phase 2 : Génération vidéo complète...")
        video_output = os.path.join(output_subdir, f"{video_name}_annotated.mp4")
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_output, fourcc, fps, (width, height))
        
        cap = cv2.VideoCapture(video_path)
        
        colors = {
            'person': (0, 255, 0),
            'backpack': (255, 0, 0),
            'handbag': (0, 0, 255),
            'suitcase': (255, 255, 0),
            'cell phone': (255, 0, 255)
        }
        
        for frame_idx in tqdm(range(total_frames), desc="Génération vidéo", unit="frame"):
            ret, frame = cap.read()
            if not ret:
                break
            
            # Trouver les détections à utiliser
            # Si frame détectée : utilise les vraies détections
            # Sinon : utilise la frame détectée la plus proche
            if frame_idx in detections:
                current_detections = detections[frame_idx]
            else:
                # Trouver la frame détectée précédente
                closest_frame = (frame_idx // detection_stride) * detection_stride
                current_detections = detections.get(closest_frame, [])
            
            # Dessiner les boîtes
            for det in current_detections:
                x1, y1, x2, y2 = map(int, det['bbox'])
                color = colors.get(det['class'], (128, 128, 128))
                
                # Boîte
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Label
                label = f"{det['class']} #{det['id']} {det['confidence']:.2f}"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(frame, (x1, y1-20), (x1+w, y1), color, -1)
                cv2.putText(frame, label, (x1, y1-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            # Indicateur de frame interpolée
            if frame_idx not in detections:
                cv2.putText(frame, "Interpolated", (10, height-20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            out.write(frame)
        
        cap.release()
        out.release()
        
        print(f"✅ Vidéo complète : {video_output}")
        print(f"   Durée : {total_frames/fps:.1f}s (identique à l'entrée)")
    
    # Stats
    total_dets = sum(len(objs) for objs in detections.values())
    unique_ids = len(set(obj['id'] for frame in detections.values() for obj in frame))
    
    print(f"\n📈 Statistiques :")
    print(f"   • Détections : {total_dets}")
    print(f"   • Objets uniques : {unique_ids}")
    print(f"   • Frames analysées : {len(detections)}/{total_frames} ({len(detections)/total_frames*100:.1f}%)")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python track_with_full_video.py <video.mp4> [stride]")
        print("\nExemples :")
        print("  python track_with_full_video.py video.mp4 3")
        print("    → Détecte sur 1/3 des frames, génère vidéo complète\n")
        sys.exit(1)
    
    video = sys.argv[1]
    stride = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    
    track_video_smart(video, detection_stride=stride, full_video=True)