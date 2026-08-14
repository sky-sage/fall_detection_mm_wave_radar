import os
import json
import time
import threading
import numpy as np
import joblib

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from sklearn.cluster import DBSCAN

# ============================================================
# CONFIG
# ============================================================

WATCH_PATH = r"C:\ti\radar_toolbox_3_30_00_06\tools\visualizers\Applications_Visualizer\Industrial_Visualizer\binData"

# 🔴 PUT YOUR MODEL PATH HERE
MODEL_PATH = r"laying_standing_model.pkl"

MIN_POINTS = 50
EPS = 0.25
MIN_SAMPLES = 10

POSTURE_LABELS = ["laying", "Standing"]

# ============================================================
# FEATURE EXTRACTION
# ============================================================

def load_features(json_path):
    times = []
    features = []
    valid_mask = []

    with open(json_path) as f:
        data = json.load(f)

    t = 0
    for frame in data.get("data", []):
        pc = (
            frame.get("frameData", {}).get("pointCloud")
            or frame.get("frameData", {}).get("trackData")
            or []
        )

        pts = []
        for p in pc:
            if isinstance(p, dict):
                pts.append([p.get("posX", 0), p.get("posY", 0), p.get("posZ", 0)])
            elif isinstance(p, (list, tuple)) and len(p) >= 3:
                pts.append([p[0], p[1], p[2]])

        if len(pts) < MIN_POINTS:
            valid_mask.append(False)
            t += 1
            continue

        pts = np.array(pts)

        db = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES).fit(pts[:, :2])
        labels = db.labels_

        valid = labels[labels != -1]
        if len(valid) == 0:
            valid_mask.append(False)
            t += 1
            continue

        largest = max(set(valid), key=list(valid).count)
        cluster = pts[labels == largest]

        if len(cluster) < MIN_POINTS:
            valid_mask.append(False)
            t += 1
            continue

        z = cluster[:, 2]

        features.append([
            z.max(),
            z.mean(),
            np.ptp(z),
            z.std(),
            len(cluster)
        ])

        times.append(t)
        valid_mask.append(True)
        t += 1

    return np.array(times), np.array(features), np.array(valid_mask)

# ============================================================
# CLASSIFICATION (TERMINAL OUTPUT)
# ============================================================

def classify_json(model, json_path):
    print("\n" + "=" * 80)
    print(f"[PROCESSING] {json_path}")
    print("=" * 80)

    try:
        times, X, valid_mask = load_features(json_path)
    except Exception as e:
        print(f"[ERROR] Failed to read JSON: {e}")
        return

    if len(X) == 0:
        print("[WARNING] No valid human frames found.")
        return

    y_pred = model.predict(X)

    pred_idx = 0
    standing_streak = 0
    fall_frame = None

    for frame_idx, is_valid in enumerate(valid_mask):
        if not is_valid:
            print(f"Frame {frame_idx}: No Human")
            standing_streak = 0
            continue

        label = POSTURE_LABELS[y_pred[pred_idx]]
        print(f"Frame {frame_idx}: {label}")

        # ✅ Count consecutive standing frames
        if label == "Standing":
            standing_streak += 1

        elif label == "laying":
            if standing_streak >= 5:
                fall_frame = frame_idx
                print("\n🚨🚨🚨 FALL DETECTED 🚨🚨🚨")
                print(f"Fall detected at frame {fall_frame}")
                print("Condition met: 5 previous Standing frames")
                print("System continuing to next file...\n")
                break
            else:
                print(
                    f"[INFO] Laying detected but only "
                    f"{standing_streak} previous Standing frames"
                )
            standing_streak = 0

        else:
            standing_streak = 0

        pred_idx += 1

    print(f"[DONE] Finished processing {os.path.basename(json_path)}")
    
# ============================================================
# WATCHDOG HANDLER
# ============================================================

class JsonWatchHandler(FileSystemEventHandler):
    def __init__(self, model):
        self.model = model
        self.processed = set()

    def on_created(self, event):
        if event.is_directory:
            return

        if not event.src_path.lower().endswith(".json"):
            return

        # Avoid double triggers
        if event.src_path in self.processed:
            return

        time.sleep(0.5)  # ensure write completion

        self.processed.add(event.src_path)
        print(f"\n[WATCHDOG] New JSON detected:")
        print(event.src_path)

        classify_json(self.model, event.src_path)

# ============================================================
# MAIN
# ============================================================

def start_watchdog(model):
    handler = JsonWatchHandler(model)
    observer = Observer()
    observer.schedule(handler, WATCH_PATH, recursive=True)
    observer.start()

    print("\n[WATCHDOG] Monitoring started...")
    print(f"[PATH] {WATCH_PATH}")
    print("[MODE] Fully automatic | Terminal output only\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()

    observer.join()

if __name__ == "__main__":
    print("[INIT] Loading model...")
    model = joblib.load(MODEL_PATH)
    print("[INIT] Model loaded successfully")

    start_watchdog(model)
