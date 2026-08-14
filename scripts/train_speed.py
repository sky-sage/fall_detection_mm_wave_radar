import os
import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import joblib

from sklearn.cluster import DBSCAN
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# ============================================================
# CONFIG
# ============================================================

DATA_FOLDER = "crouch1"
PREFIX = "testb"
FILE_RANGE = (1, 21)

MIN_POINTS = 50
DT = 0.1  # seconds between frames (adjust to radar FPS)

NO_FALL = 0
FALL = 1

# ============================================================
# LOAD + HUMAN EXTRACTION
# ============================================================

def extract_motion_features(folder, prefix, start, end):
    features = []
    labels = []
    times = []

    prev_mean_z = None
    prev_vz = None
    t = 0

    for i in range(start, end + 1):
        path = os.path.join(folder, f"{prefix}_{i}.json")
        if not os.path.exists(path):
            continue

        with open(path) as f:
            data = json.load(f)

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
                continue

            pts = np.array(pts)

            # -----------------------------
            # DBSCAN (human isolation)
            # -----------------------------
            db = DBSCAN(eps=0.25, min_samples=10).fit(pts[:, :2])
            lbls = db.labels_
            valid = lbls[lbls != -1]
            if len(valid) == 0:
                continue

            largest = max(set(valid), key=list(valid).count)
            human = pts[lbls == largest]

            if len(human) < MIN_POINTS:
                continue

            mean_z = human[:, 2].mean()

            # -----------------------------
            # Velocity & acceleration
            # -----------------------------
            if prev_mean_z is None:
                prev_mean_z = mean_z
                prev_vz = 0
                continue

            vz = (mean_z - prev_mean_z) / DT
            az = (vz - prev_vz) / DT

            # -----------------------------
            # Feature vector
            # -----------------------------
            features.append([
                vz,            # vertical velocity
                az,            # vertical acceleration
                mean_z,        # height context
                human[:,2].std()
            ])

            times.append(t)

            # -----------------------------
            # TEMP training rule (physics)
            # -----------------------------
            label = FALL if (vz < -1.0 and az < -5.0) else NO_FALL
            labels.append(label)

            prev_mean_z = mean_z
            prev_vz = vz
            t += 1

    return np.array(times), np.array(features), np.array(labels)

# ============================================================
# MAIN
# ============================================================

def main():
    times, X, y = extract_motion_features(DATA_FOLDER, PREFIX, *FILE_RANGE)

    if len(X) == 0:
        raise RuntimeError("No motion samples extracted")

    # -----------------------------
    # ML model
    # -----------------------------
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression())
    ])

    model.fit(X, y)
    joblib.dump(model, "fall_motion_model.pkl")

    print("\nClassification Report:")
    print(classification_report(y, model.predict(X),
          target_names=["NO_FALL", "FALL"]))

    # ========================================================
    # INTERACTIVE PLOT (hover shows v & a)
    # ========================================================

    fig, ax = plt.subplots(figsize=(10,5))
    sc = ax.scatter(
        times,
        X[:,0],
        c=y,
        cmap="coolwarm",
        s=40
    )

    ax.set_xlabel("Time (frames)")
    ax.set_ylabel("Vertical Velocity (m/s)")
    ax.set_title("Fall Detection using Vertical Motion")

    annot = ax.annotate(
        "",
        xy=(0,0),
        xytext=(15,15),
        textcoords="offset points",
        bbox=dict(boxstyle="round", fc="w"),
        arrowprops=dict(arrowstyle="->")
    )
    annot.set_visible(False)

    def update_annot(ind):
        i = ind["ind"][0]
        annot.xy = (times[i], X[i,0])
        annot.set_text(
            f"v = {X[i,0]:.2f} m/s\n"
            f"a = {X[i,1]:.2f} m/s²"
        )
        annot.get_bbox_patch().set_alpha(0.9)

    def hover(event):
        vis = annot.get_visible()
        if event.inaxes == ax:
            cont, ind = sc.contains(event)
            if cont:
                update_annot(ind)
                annot.set_visible(True)
                fig.canvas.draw_idle()
            elif vis:
                annot.set_visible(False)
                fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", hover)
    plt.tight_layout()
    plt.show()

# ============================================================
# ENTRY
# ============================================================

if __name__ == "__main__":
    main()
