import os
import json
import time
import numpy as np

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from sklearn.cluster import DBSCAN

# ============================================================
# CONFIG
# ============================================================

WATCH_PATH = r"C:\ti\radar_toolbox_3_30_00_06\tools\visualizers\Applications_Visualizer\Industrial_Visualizer\binData"

DT = 0.1                     # seconds per frame (match radar FPS)
FALL_V = -4.0                # m/s (downward)

# DBSCAN params
MIN_POINTS = 50
EPS = 0.25
MIN_SAMPLES = 10

# Sanity guards
MIN_HUMAN_Z = 0.3             # meters
MAX_HUMAN_Z = 2.5             # meters
MAX_HUMAN_V = 8.0             # m/s (absolute)

# ============================================================
# MOTION EXTRACTION
# ============================================================

def extract_motion(json_path):
    with open(json_path) as f:
        data = json.load(f)

    prev_mean_z = None
    records = []

    for frame_idx, frame in enumerate(data.get("data", [])):
        pc = (
            frame.get("frameData", {}).get("pointCloud")
            or frame.get("frameData", {}).get("trackData")
            or []
        )

        pts = []
        for p in pc:
            if isinstance(p, dict):
                pts.append([p.get("posX",0), p.get("posY",0), p.get("posZ",0)])
            elif isinstance(p, (list, tuple)) and len(p) >= 3:
                pts.append([p[0], p[1], p[2]])

        if len(pts) < MIN_POINTS:
            records.append((frame_idx, None))
            continue

        pts = np.array(pts)

        # -----------------------------
        # DBSCAN (human isolation)
        # -----------------------------
        db = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES).fit(pts[:, :2])
        labels = db.labels_
        valid = labels[labels != -1]

        if len(valid) == 0:
            records.append((frame_idx, None))
            continue

        largest = max(set(valid), key=list(valid).count)
        human = pts[labels == largest]

        if len(human) < MIN_POINTS:
            records.append((frame_idx, None))
            continue

        mean_z = human[:, 2].mean()

        if prev_mean_z is None:
            prev_mean_z = mean_z
            records.append((frame_idx, None))
            continue

        vz = (mean_z - prev_mean_z) / DT
        prev_mean_z = mean_z

        records.append((frame_idx, (mean_z, vz)))

    return records

# ============================================================
# CLASSIFICATION
# ============================================================

def classify_json(json_path):
    print("\n" + "=" * 80)
    print(f"[PROCESSING] {json_path}")
    print("=" * 80)

    try:
        records = extract_motion(json_path)
    except Exception as e:
        print(f"[ERROR] {e}")
        return

    for frame_idx, data in records:
        if data is None:
            print(f"Frame {frame_idx}: No Human")
            continue

        mean_z, vz = data

        # -----------------------------
        # SANITY GUARDS
        # -----------------------------
        if mean_z < MIN_HUMAN_Z or mean_z > MAX_HUMAN_Z:
            print(f"Frame {frame_idx}: Invalid Z ({mean_z:.2f} m) — ignored")
            continue

        if abs(vz) > MAX_HUMAN_V:
            print(f"Frame {frame_idx}: Unrealistic velocity ({vz:.2f} m/s) — ignored")
            continue
        # -----------------------------

        print(
            f"Frame {frame_idx} | "
            f"Z={mean_z:.2f} m | "
            f"v={vz:.2f} m/s"
        )

        # -----------------------------
        # FALL RULE (velocity only)
        # -----------------------------
        if vz <= FALL_V:
            print("\n🚨🚨🚨 FALL DETECTED 🚨🚨🚨")
            print(f"Frame {frame_idx}")
            print(f"Vertical velocity = {vz:.2f} m/s")
            return

    print("[DONE] No fall detected in file.")

# ============================================================
# WATCHDOG HANDLER
# ============================================================

class JsonWatchHandler(FileSystemEventHandler):
    def __init__(self):
        self.processed = set()

    def on_created(self, event):
        if event.is_directory:
            return

        if not event.src_path.lower().endswith(".json"):
            return

        if event.src_path in self.processed:
            return

        time.sleep(0.5)  # ensure write completion
        self.processed.add(event.src_path)

        print("\n[WATCHDOG] New JSON detected:")
        print(event.src_path)

        classify_json(event.src_path)

# ============================================================
# MAIN
# ============================================================

def start_watchdog():
    handler = JsonWatchHandler()
    observer = Observer()
    observer.schedule(handler, WATCH_PATH, recursive=True)
    observer.start()

    print("\n[WATCHDOG] Monitoring started")
    print(f"[PATH] {WATCH_PATH}")
    print("[MODE] Velocity-only fall detection\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()

    observer.join()

if __name__ == "__main__":
    start_watchdog()
