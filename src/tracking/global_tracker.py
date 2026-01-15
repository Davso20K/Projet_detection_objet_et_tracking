import json
import os
import glob
import numpy as np
from datetime import datetime, timedelta

# Configuration
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
TRACKING_DIR = os.path.join(PROJECT_ROOT, "data/outputs/tracking")
OUTPUT_FILE = os.path.join(PROJECT_ROOT, "data/outputs/global_tracks.json")

# Heuristic configs
MAX_TIME_GAP_SECONDS = 30 # Max time to travel between cameras
MIN_CONFIDENCE = 0.5

def load_tracks():
    tracks = {} # camera_name -> { frame_idx -> [objects] }
    files = glob.glob(os.path.join(TRACKING_DIR, "*_tracks.json"))
    for f in files:
        cam_name = os.path.basename(f).replace("_tracks.json", "")
        with open(f, 'r') as json_f:
            data = json.load(json_f)
            # Convert keys to int
            tracks[cam_name] = {int(k): v for k, v in data.items()}
    return tracks

def generate_global_ids():
    """
    Very simple heuristic:
    If a track ends in Camera A, and a new track starts in Camera B shortly after,
    link them.
    
    Real ReID would use visual embeddings.
    """
    local_tracks = load_tracks()
    if not local_tracks:
        print("No local tracks found.")
        return

    # 1. flatten to list of "Track Segments": (cam, local_id, start_time, end_time, class)
    # Since we heavily rely on "frame_idx", we need FPS to get relative time.
    # Assuming 30 FPS for all for simulation.
    FPS = 30.0
    
    segments = []
    
    for cam, frames in local_tracks.items():
        # Group by object ID
        obj_sightings = {} # local_id -> {start_frame, end_frame, class}
        
        for frame_idx, objs in frames.items():
            for obj in objs:
                oid = obj['id']
                cls = obj['class']
                if oid not in obj_sightings:
                    obj_sightings[oid] = {'start': frame_idx, 'end': frame_idx, 'class': cls}
                else:
                    obj_sightings[oid]['end'] = max(obj_sightings[oid]['end'], frame_idx)
                    
        for oid, data in obj_sightings.items():
            segments.append({
                "global_id": None, # To be assigned
                "cam": cam,
                "local_id": oid,
                "start_t": data['start'] / FPS,
                "end_t": data['end'] / FPS,
                "class": data['class']
            })
            
    # Sort by start time
    segments.sort(key=lambda x: x['start_t'])
    
    # 2. Assign Global IDs
    next_global_id = 1
    
    # List of active global tracks: {id, last_seen_time, last_class}
    active_globals = []
    
    for seg in segments:
        # Try to match with an existing global track
        match_found = False
        
        # Look for a recent track of same class
        # (Reverse iterate to find most recent)
        for g_track in reversed(active_globals):
            time_gap = seg['start_t'] - g_track['last_seen_time']
            
            # Constraints
            if 0 < time_gap < MAX_TIME_GAP_SECONDS:
                if g_track['last_class'] == seg['class']:
                    # Match found!
                    seg['global_id'] = g_track['id']
                    g_track['last_seen_time'] = seg['end_t'] # update
                    match_found = True
                    break
        
        if not match_found:
            # Create new global track
            seg['global_id'] = next_global_id
            active_globals.append({
                'id': next_global_id,
                'last_seen_time': seg['end_t'],
                'last_class': seg['class']
            })
            next_global_id += 1
            
    # 3. Output mapping
    # structure: global_id -> list of {cam, local_id, start_t, end_t}
    global_results = {}
    for seg in segments:
        gid = seg['global_id']
        if gid not in global_results:
            global_results[gid] = {
                "class": seg['class'],
                "history": []
            }
        global_results[gid]["history"].append({
            "camera": seg['cam'],
            "local_id": seg['local_id'],
            "interval": [seg['start_t'], seg['end_t']]
        })
        
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(global_results, f, indent=4)
        
    print(f"Global ReID complete. Found {len(global_results)} unique identities across network.")

if __name__ == "__main__":
    generate_global_ids()
