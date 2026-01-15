# Projet CNN APEKE : Surveillance et Analyse Vidéo

## Informations Générales
* **Étudiant** : AFOMALE Komi David Frank
* **UE** : MTH2329 
* **Professeur** : M. APEKE
* **Date** : Janvier 2026

## Description du Projet
Ce projet implémente un pipeline complet de traitement vidéo pour la surveillance de la DRSI. L'objectif est de détecter, suivre et analyser les mouvements d'objets (personnes, sacs, téléphones) à travers un réseau de caméras.

Le système permet notamment :
* La détection d'objets en temps réel.
* Le suivi individuel des cibles (Tracking).
* La Re-Identification (ReID) pour suivre un sujet entre différentes caméras.
* La détection d'intrusions dans des zones prédéfinies (ROI).

## Architecture Technique
Le projet s'appuie sur des technologies de pointe en vision par ordinateur :
* **Détection** : YOLOv8 (v8n) pour un compromis optimal entre précision et vitesse.
* **Tracking** : ByteTrack pour le suivi robuste des trajectoires.
* **Interface & Visualisation** : Streamlit pour le dashboard et Plotly pour les analyses.

## Structure du Dossier
```text
Projet_cnn_apeke/
├── data/               # Données (brutes et extraites)
│   └── raw/            # Vidéos sources (.mp4)
├── src/                # Code source Python
│   ├── alerting/       # Gestion des alertes d'intrusion
│   ├── analysis/       # Analyse des comportements
│   ├── config/         # Configuration des caméras et zones (JSON)
│   ├── detection/      # Logique de détection YOLO
│   ├── tracking/       # Algorithmes de suivi (ByteTrack, Global)
│   └── ui/             # Interface utilisateur Streamlit
├── output/             # Résultats (vidéos annotées)
├── pipeline_traitement.ipynb  # Notebook principal de démonstration
└── requirements.txt    # Dépendances du projet
```

## Installation
1.  **Créer un environnement virtuel** :
    ```bash
    python -m venv venv
    source venv/bin/activate  # Sur Windows: venv\Scripts\activate
    ```
2.  **Installer les dépendances** :
    ```bash
    pip install -r requirements.txt
    ```

## Utilisation
### Notebook
Pour explorer la méthodologie étape par étape, ouvrez et exécutez le fichier `pipeline_traitement.ipynb`.

### Dashboard Streamlit (mis en standby)
Pour lancer l'interface de visualisation :
```bash
streamlit run src/ui/app.py
```

## Configuration
Les paramètres des caméras et les zones d'alerte (ROI) sont configurables dans le dossier `src/config/` via les fichiers `cameras.json` et `rois.json`.
