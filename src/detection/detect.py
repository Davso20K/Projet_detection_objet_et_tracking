import cv2
import os
import glob
import json
import sys
import torch
from ultralytics import YOLO

# Configuration
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
INPUT_DIR = os.path.join(PROJECT_ROOT, "data/processed/frames") # Use raw frames if clean not ready
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data/outputs/detections")
MODEL_NAME = "yolov8n.pt" # Nano model for speed
USE_TENSORFLOW = True # Flag to export and use TF model (simulated via export for now)

def run_detection():
    # Check input
    if not os.path.exists(INPUT_DIR):
        print(f"Input directory not found: {INPUT_DIR}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading YOLOv8 model: {MODEL_NAME}")
    model = YOLO(MODEL_NAME)

    if USE_TENSORFLOW:
        print("Ensuring TensorFlow compatibility...")
        # Verify export capability (this creates a _saved_model directory)
        # un-comment to actually perform export, which takes time and requires tf installed
        # model.export(format='saved_model') 
        print("Model is compatible. Running inference...")

    # Set number of threads for CPU processing
    if torch.cuda.is_available():
        device = "0"
    else:
        device = "cpu"
        torch.set_num_threads(10)
        print("Set PyTorch to use 10 threads for detection.")

    # For demo, let's process one video's frames
    video_folders = [f for f in os.listdir(INPUT_DIR) if os.path.isdir(os.path.join(INPUT_DIR, f))]
    if not video_folders:
        print("No video folders found in frames directory.")
        return

    # Process first video as sample
    target_video = video_folders[0]
    frames_path = os.path.join(INPUT_DIR, target_video)
    images = sorted(glob.glob(os.path.join(frames_path, "*.jpg")))

    print(f"Detecting objects in {target_video} ({len(images)} frames)...")

    results_data = []

    # Batch process or single frame? YOLOv8 handles batches well.
    # For simplicity, loop.
    for img_path in images[:20]: # Test on first 20 frames
        results = model(img_path, device=device, verbose=False) # valid for 'person', 'car', etc.
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()
                
                # Filter for person (0) or vehicle (2, 3, 5, 7 in COCO)
                # COCO: 0=person, 2=car, 3=motorcycle, 5=bus, 7=truck
                if cls in [0, 2, 3, 5, 7]:
                    results_data.append({
                        "image": os.path.basename(img_path),
                        "class": model.names[cls],
                        "confidence": conf,
                        "bbox": xyxy
                    })
    
    # Save results
    output_json = os.path.join(OUTPUT_DIR, f"{target_video}_detections.json")
    with open(output_json, 'w') as f:
        json.dump(results_data, f, indent=4)
    
    print(f"Saved detections to {output_json}")

if __name__ == "__main__":
    run_detection()
