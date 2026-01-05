
import os, json
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
import matplotlib.pyplot as plt
import joblib

from sklearn.cluster import DBSCAN

# ============================================================
# CONFIG (MUST MATCH TRAINING)
# ============================================================

MIN_POINTS = 50
EPS = 0.25
MIN_SAMPLES = 10

# class 0 -> fall/laying, class 1 -> standing
POSTURE_LABELS = ["laying", "Standing"]

# ============================================================
# FEATURE EXTRACTION (MATCHES TRAINING)
# ============================================================

def load_features(json_path):
    times = []
    features = []
    valid_mask = []

    with open(json_path) as f:
        data = json.load(f)

    t = 0
    for frame in data.get("data", []):
        pc = frame["frameData"].get("pointCloud") \
             or frame["frameData"].get("trackData") \
             or []

        pts = []
        for p in pc:
            if isinstance(p, dict):
                pts.append([p.get("posX",0), p.get("posY",0), p.get("posZ",0)])
            elif isinstance(p, (list,tuple)) and len(p) >= 3:
                pts.append([p[0], p[1], p[2]])

        if len(pts) < MIN_POINTS:
            valid_mask.append(False)
            t += 1
            continue

        pts = np.array(pts)

        # -----------------------------
        # DBSCAN (XY clustering)
        # -----------------------------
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
            z.max(),           # max height
            z.mean(),          # mean height
            np.ptp(z),         # height range
            z.std(),           # height std
            len(cluster)       # density
        ])

        times.append(t)
        valid_mask.append(True)
        t += 1

    return np.array(times), np.array(features), np.array(valid_mask)

# ============================================================
# CLASSIFICATION + FALL DETECTION
# ============================================================

def classify_and_plot(model, json_path):
    times, X, valid_mask = load_features(json_path)

    if len(X) == 0:
        messagebox.showerror("Error", "No valid human frames found.")
        return

    y_pred = model.predict(X)

    full_labels = []
    pred_idx = 0
    fall_frame = None

    # -----------------------------
    # SEQUENTIAL FRAME PROCESSING
    # -----------------------------
    for frame_idx, is_valid in enumerate(valid_mask):
        if not is_valid:
            full_labels.append(f"Frame {frame_idx}: No Human")
            continue

        label = POSTURE_LABELS[y_pred[pred_idx]]
        full_labels.append(f"Frame {frame_idx}: {label}")

        # FALL DETECTED → STOP
        if label == "laying":
            fall_frame = frame_idx
            break

        pred_idx += 1

    # -----------------------------
    # SHOW TEXT TIMELINE
    # -----------------------------
    result_window = tk.Toplevel()
    result_window.title("Classification Timeline")

    text_box = tk.Text(result_window, wrap="word", width=80, height=25)
    text_box.insert("1.0", "\n".join(full_labels))
    text_box.pack(expand=True, fill="both")

    # -----------------------------
    # FALL WARNING (AFTER TIMELINE)
    # -----------------------------
    if fall_frame is not None:
        messagebox.showwarning(
            "FALL DETECTED",
            f"Fall detected at frame {fall_frame}!\nSystem halted."
        )
        return

    # -----------------------------
    # OPTIONAL PLOT (NO FALL CASE)
    # -----------------------------
    max_z_vals = X[:, 0]

    plt.figure(figsize=(10,5))
    plt.plot(times, max_z_vals, label="Max Height (m)")
    plt.scatter(times, max_z_vals, c=y_pred, cmap="coolwarm", label="Prediction")
    plt.xlabel("Time (frames)")
    plt.ylabel("Height (m)")
    plt.title(f"Posture Classification: {os.path.basename(json_path)}")
    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================================================
# UI
# ============================================================

def main():
    root = tk.Tk()
    root.title("Buster Radar Posture & Fall Detector")

    model = None

    def load_model():
        nonlocal model
        path = filedialog.askopenfilename(
            title="Select model.pkl",
            filetypes=[("Pickle files", "*.pkl")]
        )
        if path:
            model = joblib.load(path)
            messagebox.showinfo("Model Loaded", f"Loaded model:\n{path}")

    def load_json():
        if model is None:
            messagebox.showerror("Error", "Load a model first.")
            return

        path = filedialog.askopenfilename(
            title="Select radar JSON file",
            filetypes=[("JSON files", "*.json")]
        )
        if path:
            classify_and_plot(model, path)

    tk.Button(root, text="Load Model", command=load_model, width=35).pack(pady=10)
    tk.Button(root, text="Load JSON & Analyze", command=load_json, width=35).pack(pady=10)

    root.mainloop()

if __name__ == "__main__":
    main()
