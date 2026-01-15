import streamlit as st
import cv2
import os
import json
import glob
import numpy as np
import time
from datetime import datetime

# Page config
st.set_page_config(page_title="Supervision CCTV - Intrusion Detection", layout="wide")

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
TRACKING_DIR = os.path.join(PROJECT_ROOT, "data/outputs/tracking")
ALERTS_FILE = os.path.join(PROJECT_ROOT, "data/outputs/alerts.log")

# Helper Functions
def load_tracking_data(video_name):
    """Load tracking JSON for a specific video."""
    base_name = os.path.splitext(video_name)[0]
    json_path = os.path.join(TRACKING_DIR, f"{base_name}_tracks.json")
    
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            data = json.load(f)
            return {int(k): v for k, v in data.items()}
    return {}

def draw_detections(frame, frame_idx, tracks):
    """Draw bounding boxes and IDs on the frame."""
    if frame_idx in tracks:
        for obj in tracks[frame_idx]:
            bbox = obj['bbox']
            oid = obj['id']
            cls = obj['class']
            conf = obj.get('confidence', 0.0)
            
            x1, y1, x2, y2 = map(int, bbox)
            
            # Distinct colors
            if cls == 'person':
                color = (0, 255, 0) # Green
            elif cls in ['backpack', 'handbag', 'suitcase']:
                color = (0, 165, 255) # Orange
            elif cls == 'cell phone':
                color = (255, 0, 255) # Magenta
            else:
                color = (255, 0, 0) # Blue
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{cls} {conf:.1f}"
            cv2.putText(frame, label, (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame

def get_video_files():
    return sorted([f for f in os.listdir(DATA_DIR) if f.lower().endswith(('.mp4', '.avi', '.mp4'))])

def main():
    st.title("🚨 Supervision Dashboard - Multi-Camera Network")
    
    st.sidebar.title("Settings")
    view_mode = st.sidebar.radio("View Mode", ["Détection", "Global Tracking Analytics"])
    
    video_files = get_video_files()
    
    if view_mode == "Détection":
        selected_video = st.selectbox("Sélectionner une Caméra", video_files)
        
        if selected_video:
            col1, col2 = st.columns([3, 1])
            
            with col1:
                st_display = st.empty()
                
            with col2:
                st.subheader("Stats en Temps Réel")
                st_count = st.metric("Objets Détectés", 0)
                st_fps = st.empty()
                
            if st.button("Démarrer le Flux"):
                path = os.path.join(DATA_DIR, selected_video)
                cap = cv2.VideoCapture(path)
                
                # Get video properties
                orig_fps = cap.get(cv2.CAP_PROP_FPS)
                if orig_fps <= 0: orig_fps = 30
                
                track_data = load_tracking_data(selected_video)
                
                prev_time = time.time()
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    # Original dimensions to decide resize
                    h, w = frame.shape[:2]
                    is_portrait = h > w
                    
                    if is_portrait:
                        new_h = 480 # Larger height for portrait
                        new_w = int(w * (new_h / h))
                    else:
                        new_w = 854
                        new_h = int(h * (new_w / w))
                        
                    frame = cv2.resize(frame, (new_w, new_h))
                    
                    # Exact frame position (0-indexed to match tracking JSON)
                    current_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                    
                    # Draw detections (Sync with frame)
                    frame = draw_detections(frame, current_pos, track_data)
                    
                    obj_count = len(track_data.get(current_pos, []))
                    st_count.metric("Objets Détectés", obj_count)
                    
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    st_display.image(frame, channels="RGB", use_container_width=True)
                    
                    # FPS Control to match real speed
                    time_elapsed = time.time() - prev_time
                    time_to_wait = (1.0 / orig_fps) - time_elapsed
                    if time_to_wait > 0:
                        time.sleep(time_to_wait)
                    
                    # Actual UI FPS display
                    actual_fps = 1.0 / (time.time() - prev_time)
                    st_fps.caption(f"Vitesse: {actual_fps:.1f} FPS")
                    prev_time = time.time()

    elif view_mode == "Global Tracking Analytics":
        st.header("Analyse de Tracking Multi-Caméras")
        
        global_file = os.path.join(PROJECT_ROOT, "data/outputs/global_tracks.json")
        if not os.path.exists(global_file):
            st.error("Données de tracking global introuvables.")
            return

        with open(global_file, 'r') as f:
            g_tracks = json.load(f)

        # Graph Visualization
        st.subheader("Graphe du Réseau de Caméras")
        
        # We can build a simple adjacency graph from transitions
        edges = set()
        for obj_id, info in g_tracks.items():
            history = info['history']
            for i in range(len(history) - 1):
                cam_a = history[i]['camera']
                cam_b = history[i+1]['camera']
                if cam_a != cam_b:
                    edges.add(tuple(sorted((cam_a, cam_b))))
        
        # Simple Graphviz
        import graphviz
        dot = graphviz.Digraph(comment='Camera Network')
        dot.attr(rankdir='LR')
        
        # All known cameras
        all_cams = set()
        for obj_id, info in g_tracks.items():
            for entry in info['history']:
                all_cams.add(entry['camera'])
        
        for cam in all_cams:
            dot.node(cam, cam.replace("CAMERA_", "").replace("_", " "), shape='box', style='filled', fillcolor='lightblue')
        
        for cam_a, cam_b in edges:
            dot.edge(cam_a, cam_b)
            
        st.graphviz_chart(dot)

        # Object Search
        st.divider()
        search_id = st.text_input("Rechercher un Object ID (ex: 1)", "")
        
        if search_id in g_tracks:
            obj_info = g_tracks[search_id]
            st.write(f"### Historique pour l'Objet #{search_id} ({obj_info['class']})")
            
            # Highlight path on graph
            history = obj_info['history']
            highlight_dot = graphviz.Digraph()
            highlight_dot.attr(rankdir='LR')
            
            cameras_visited = []
            for i, entry in enumerate(history):
                c = entry['camera']
                label = f"{i+1}. {c.replace('CAMERA_', '')}"
                highlight_dot.node(c, c.replace('CAMERA_', ''), color='red', penwidth='3')
                cameras_visited.append(c)
                
            for i in range(len(cameras_visited) - 1):
                highlight_dot.edge(cameras_visited[i], cameras_visited[i+1], color='red', penwidth='2')
            
            st.graphviz_chart(highlight_dot)
            
            # Detailed table
            st.table(history)
        elif search_id:
            st.warning("ID non trouvé.")
        
        with st.expander("Voir les données brutes (JSON)"):
            st.json(g_tracks)

if __name__ == "__main__":
    main()
