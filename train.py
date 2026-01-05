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
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

# ------------------------------------------------------------------
# DATASET / HARDWARE METADATA
# ------------------------------------------------------------------
# Hardware: Texas Instruments AWR6843 (see datasheet: https://www.ti.com/product/AWR6843)
# Radar mounting height: ~2.0 meters above ground
# Recording environment: classroom (indoor)
# Subjects: single-person recordings (single-person metrics)
# Labeling: pseudolabeling was used to generate training labels from replay data
# Notes: these metadata entries are informational and used to document
#       assumptions made during feature extraction and model training.
# ------------------------------------------------------------------

# ============================================================
# CONFIG
# ============================================================

DATA_FOLDER = "crouch1"
PREFIX = "testb"
FILE_RANGE = (1, 21)

MIN_POINTS = 50

laying = 0
standing = 1

# ============================================================
# LOAD + HUMAN EXTRACTION (DBSCAN)
# ============================================================

def extract_human_features(folder, prefix, start, end):
    features = []
    labels = []
    times = []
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
            # DBSCAN on XY (human isolation)
            # -----------------------------
            db = DBSCAN(eps=0.25, min_samples=10).fit(pts[:, :2])
            labels_db = db.labels_

            valid = labels_db[labels_db != -1]
            if len(valid) == 0:
                continue

            largest = max(set(valid), key=list(valid).count)
            cluster_pts = pts[labels_db == largest]

            if len(cluster_pts) < MIN_POINTS:
                continue

            # -----------------------------
            # Feature extraction (human-only)
            # -----------------------------
            z = cluster_pts[:, 2]

            max_z = z.max()
            mean_z = z.mean()
            z_range = np.ptp(z)
            std_z = z.std()
            num_points = len(cluster_pts)

            features.append([max_z, mean_z, z_range, std_z, num_points])
            times.append(t)

            # ------------------------------------------------
            # TEMPORARY LABEL RULE (for training only)
            # ------------------------------------------------
            # standing → taller vertical extent
            label = standing if max_z > 1.25 else laying
            labels.append(label)

            t += 1

    return np.array(times), np.array(features), np.array(labels)

# ============================================================
# MAIN
# ============================================================

def main():
    times, X, y = extract_human_features(DATA_FOLDER, PREFIX, *FILE_RANGE)

    if len(X) == 0:
        raise RuntimeError("No valid human clusters extracted.")

    # -----------------------------
    # ML Model (learned boundary)
    # -----------------------------
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression())
    ])

    model.fit(X, y)
    joblib.dump(model, "laying_standing_model.pkl")

    y_pred = model.predict(X)

    # -----------------------------
    # Metrics table
    # -----------------------------
    class_names = {laying: "laying", standing: "standing"}
    rows = []

    for cls, name in class_names.items():
        y_true_cls = (y == cls).astype(int)
        y_pred_cls = (y_pred == cls).astype(int)

        rows.append({
            "Posture": name,
            "Accuracy": accuracy_score(y_true_cls, y_pred_cls),
            "Recall": recall_score(y_true_cls, y_pred_cls, zero_division=0),
            "F1 Score": f1_score(y_true_cls, y_pred_cls, zero_division=0)
        })

    df = pd.DataFrame(rows)
    print("\nPosture Classification Metrics:")
    print(df)

    # -----------------------------
    # Confusion Matrix
    # -----------------------------
    cm = confusion_matrix(y, y_pred, labels=[laying, standing])
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["laying", "standing"]
    )

    disp.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix: laying vs standing")
    plt.tight_layout()
    plt.show()

    # -----------------------------
    # Learned rule (interpretability)
    # -----------------------------
    feature_names = ["max_z", "mean_z", "z_range", "std_z", "num_points"]
    coefs = model.named_steps["clf"].coef_[0]

    print("\nLearned feature weights:")
    for f, c in zip(feature_names, coefs):
        print(f"{f:12s}: {c:.3f}")

    # -----------------------------
    # Timeline plot
    # -----------------------------
    plt.figure(figsize=(10,5))
    plt.plot(times, X[:,0], label="Max height (m)")
    plt.scatter(times, X[:,0], c=y_pred, cmap="coolwarm", label="Prediction")
    plt.xlabel("Time (frames)")
    plt.ylabel("Height (m)")
    plt.title("laying vs standing (Human-only clusters)")
    plt.legend()
    plt.tight_layout()
    plt.show()

# ============================================================
# ENTRY
# ============================================================

if __name__ == "__main__":
    main()
