import streamlit as st
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import timedelta
import cv2
import numpy as np
import os

st.set_page_config(page_title="DRSI Surveillance Dashboard", layout="wide")

# Charger les données
@st.cache_data
def load_data(path="output/global_tracks.json"):
    with open(path, 'r') as f:
        return json.load(f)

# Titre
st.title("🎥 Dashboard de Surveillance - DRSI")
st.markdown("---")

# Charger les données
try:
    tracks = load_data()
except FileNotFoundError:
    st.error("❌ Fichier global_tracks.json non trouvé. Exécutez d'abord global_tracker.py")
    st.stop()

# ============================================================================
# MÉTRIQUES PRINCIPALES
# ============================================================================
col1, col2, col3, col4 = st.columns(4)

total_objects = len(tracks)
multi_cam = sum(1 for d in tracks.values() if len(d['cameras']) > 1)
total_detections = sum(len(d['history']) for d in tracks.values())

# Calculer le temps total
total_time = sum(
    sum(seg['duration'] for seg in data['history'])
    for data in tracks.values()
)

col1.metric("Objets Suivis", total_objects)
col2.metric("Multi-Caméras", multi_cam)
col3.metric("Détections Totales", total_detections)
col4.metric("Temps Total", f"{total_time/60:.1f} min")

st.markdown("---")

# ============================================================================
# GRAPHIQUES
# ============================================================================
col_left, col_right = st.columns(2)

# Graphique 1 : Répartition par classe
with col_left:
    st.subheader("📊 Répartition par Type d'Objet")
    
    class_counts = {}
    for data in tracks.values():
        cls = data['class']
        class_counts[cls] = class_counts.get(cls, 0) + 1
    
    df_classes = pd.DataFrame(list(class_counts.items()), columns=['Classe', 'Nombre'])
    
    fig_pie = px.pie(df_classes, values='Nombre', names='Classe', 
                     color_discrete_sequence=px.colors.qualitative.Set3)
    st.plotly_chart(fig_pie, use_container_width=True)

# Graphique 2 : Activité par caméra
with col_right:
    st.subheader("📹 Activité par Caméra")
    
    camera_activity = {}
    for data in tracks.values():
        for seg in data['history']:
            cam = seg['camera']
            camera_activity[cam] = camera_activity.get(cam, 0) + 1
    
    df_cams = pd.DataFrame(list(camera_activity.items()), columns=['Caméra', 'Passages'])
    df_cams = df_cams.sort_values('Passages', ascending=True)
    
    fig_bar = px.bar(df_cams, x='Passages', y='Caméra', orientation='h',
                     color='Passages', color_continuous_scale='Blues')
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

# ============================================================================
# TRAJECTOIRES MULTI-CAMÉRAS
# ============================================================================
st.subheader("🔀 Trajectoires Multi-Caméras")

multi_cam_tracks = {gid: data for gid, data in tracks.items() 
                   if len(data['cameras']) > 1}

if multi_cam_tracks:
    # Créer un diagramme Sankey
    sources = []
    targets = []
    values = []
    labels = set()
    
    for gid, data in multi_cam_tracks.items():
        history = sorted(data['history'], key=lambda x: x['start_time'])
        
        for i in range(len(history) - 1):
            src = history[i]['camera']
            tgt = history[i+1]['camera']
            
            labels.add(src)
            labels.add(tgt)
            
            sources.append(src)
            targets.append(tgt)
            values.append(1)
    
    labels = list(labels)
    source_indices = [labels.index(s) for s in sources]
    target_indices = [labels.index(t) for t in targets]
    
    fig_sankey = go.Figure(data=[go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=labels
        ),
        link=dict(
            source=source_indices,
            target=target_indices,
            value=values
        )
    )])
    
    fig_sankey.update_layout(title_text="Flux d'Objets entre Caméras", height=400)
    st.plotly_chart(fig_sankey, use_container_width=True)
    
    # Tableau détaillé
    st.subheader("Détails des Trajets")
    
    traj_data = []
    for gid, data in multi_cam_tracks.items():
        path = " → ".join(data['cameras'])
        duration = sum(s['duration'] for s in data['history'])
        
        traj_data.append({
            'ID Global': gid,
            'Type': data['class'],
            'Parcours': path,
            'Nb Caméras': len(data['cameras']),
            'Durée (s)': f"{duration:.1f}"
        })
    
    df_traj = pd.DataFrame(traj_data)
    st.dataframe(df_traj, use_container_width=True)
else:
    st.info("Aucun trajet multi-caméras détecté")

st.markdown("---")

# ============================================================================
# TIMELINE
# ============================================================================
st.subheader("⏱️ Timeline des Événements")

# Créer une timeline
timeline_data = []

for gid, data in tracks.items():
    for seg in data['history']:
        timeline_data.append({
            'ID': f"#{gid}",
            'Classe': data['class'],
            'Caméra': seg['camera'],
            'Début': seg['start_time'],
            'Fin': seg['end_time'],
            'Durée': seg['duration']
        })

df_timeline = pd.DataFrame(timeline_data)
df_timeline = df_timeline.sort_values('Début')

# Filtres
col_f1, col_f2 = st.columns(2)

with col_f1:
    selected_class = st.multiselect(
        "Filtrer par type",
        options=df_timeline['Classe'].unique(),
        default=df_timeline['Classe'].unique()
    )

with col_f2:
    selected_camera = st.multiselect(
        "Filtrer par caméra",
        options=df_timeline['Caméra'].unique(),
        default=df_timeline['Caméra'].unique()
    )

# Appliquer les filtres
df_filtered = df_timeline[
    (df_timeline['Classe'].isin(selected_class)) &
    (df_timeline['Caméra'].isin(selected_camera))
]

# Afficher le tableau
st.dataframe(df_filtered.head(50), use_container_width=True)

st.markdown("---")

# ============================================================================
# RECHERCHE D'OBJET
# ============================================================================
st.subheader("🔍 Recherche d'Objet Spécifique")

search_id = st.text_input("Entrez un ID global (ex: 1, 2, 3...)")

if search_id and search_id in tracks:
    data = tracks[search_id]
    
    st.success(f"✅ Objet trouvé : {data['class']}")
    
    col_s1, col_s2 = st.columns(2)
    
    with col_s1:
        st.metric("Nombre de caméras", len(data['cameras']))
        st.write("**Caméras :**")
        for cam in data['cameras']:
            st.write(f"  • {cam}")
    
    with col_s2:
        total_dur = sum(s['duration'] for s in data['history'])
        st.metric("Durée totale", f"{total_dur:.1f}s")
    
    st.write("**Historique complet avec captures :**")
    
    # Fonction pour extraire une frame de la vidéo
    import cv2
    import numpy as np
    
    def extract_frame_with_bbox(video_path, frame_idx, bbox):
        """Extrait une frame et découpe l'objet selon la bbox"""
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            return None
        
        # Découper selon la bbox
        x1, y1, x2, y2 = map(int, bbox)
        # Ajouter une marge de 10 pixels
        margin = 10
        h, w = frame.shape[:2]
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(w, x2 + margin)
        y2 = min(h, y2 + margin)
        
        cropped = frame[y1:y2, x1:x2]
        # Convertir BGR → RGB pour affichage
        return cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    
    # Charger les tracks locaux pour récupérer les bbox
    def load_local_track(camera_name, local_id, frame_idx):
        """Charge la bbox depuis le fichier tracks.json local"""
        track_file = f"output/{camera_name}/{camera_name}_tracks.json"
        
        if not os.path.exists(track_file):
            return None
        
        with open(track_file, 'r') as f:
            local_tracks = json.load(f)
        
        # Trouver la frame la plus proche
        frame_key = str(frame_idx)
        if frame_key in local_tracks:
            for obj in local_tracks[frame_key]:
                if obj['id'] == local_id:
                    return obj['bbox']
        
        return None
    
    # Afficher chaque segment avec image
    for i, seg in enumerate(sorted(data['history'], key=lambda x: x['start_time']), 1):
        st.write(f"---")
        st.write(f"### {i}. {seg['camera']} (Local ID #{seg['local_id']})")
        
        col_img, col_info = st.columns([1, 2])
        
        with col_img:
            # Extraire une frame du milieu du segment
            start_frame = int(seg['start_time'] * 30)  # Assume 30 FPS
            end_frame = int(seg['end_time'] * 30)
            mid_frame = (start_frame + end_frame) // 2
            
            # Trouver la vidéo source
            video_path = f"data/raw/{seg['camera']}.mp4"
            
            if os.path.exists(video_path):
                # Charger la bbox
                bbox = load_local_track(seg['camera'], seg['local_id'], mid_frame)
                
                if bbox:
                    img = extract_frame_with_bbox(video_path, mid_frame, bbox)
                    
                    if img is not None:
                        st.image(img, caption=f"Frame {mid_frame}", use_column_width=True)
                    else:
                        st.info("🖼️ Impossible d'extraire l'image")
                else:
                    st.info("🖼️ Bbox non trouvée")
            else:
                st.warning(f"⚠️ Vidéo non trouvée: {video_path}")
        
        with col_info:
            st.write(f"**⏱️ Temps:**")
            st.write(f"  • Début: {timedelta(seconds=int(seg['start_time']))}")
            st.write(f"  • Fin: {timedelta(seconds=int(seg['end_time']))}")
            st.write(f"  • Durée: {seg['duration']:.1f}s")
            st.write(f"**📍 Position:**")
            st.write(f"  • Frame: {mid_frame}")

elif search_id:
    st.warning(f"⚠️ ID '{search_id}' non trouvé")

# Footer
st.markdown("---")
st.caption("Dashboard généré à partir de global_tracks.json")