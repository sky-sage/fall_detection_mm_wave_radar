# Radar Fall Detection Project

This repository contains a radar-based fall/posture detection project built around two main scripts: `train.py` (training posture/fall models) and `classifier_rtfa.py` (runtime/watchdog classifier). The workspace also includes a set of visualizers and small GUI demos to inspect point clouds and tracks from replay JSONs or parsed frames.

## Overview
- Data flow: sensor frames or replay JSONs -> parsing step -> structured frame dict (pointCloud, tracks, clusters, classifiers) -> visualizers / demos / classifiers.

Training note: this project used pseudolabeling to produce training labels from replay data (see `train.py` for the heuristic/pseudo-label rule). Data used for training were single-person recordings captured in a classroom setting with the radar sensor mounted at a height of 2 meters.
## Key files
- `train.py` — produces a posture classifier (standing vs laying). Key steps:
  - Uses DBSCAN to isolate human cluster(s) from `pointCloud` or cluster TLVs.
  - Extracts height-related features per frame: `max_z`, `mean_z`, `z_range`, `std_z`, `num_points`.
  - Labels frames heuristically during training (e.g., `max_z > threshold` => standing).
  - Trains a scikit-learn `Pipeline` (StandardScaler + LogisticRegression) and saves `laying_standing_model.pkl` via `joblib`.
  - Notes: training incorporated pseudolabeling (heuristic labels derived from replay frames). See file header in `train.py` for dataset metadata (hardware, mounting height, environment, single-person metric usage).

- `train_speed.py` — attempts a motion-based classifier (speed/acceleration features). Key points:
  - Uses temporal information across frames and DBSCAN per frame to compute vertical velocity (`vz`) and acceleration (`az`), and other z-statistics.
  - Trains a logistic classifier saved as `fall_motion_model.pkl`.
  - This file documents the alternate strategy of using speed/motion instead of static height.

- `classifier_rtfa.py` (and `classifier_rtfa_camera.py`, `classifier_rtfa_speed.py`) — runtime scripts that process incoming replay JSONs (or run-time TLV-decoded frames) to detect falls/posture:
  - Watch a folder (e.g., `binData` or `replay` JSONs) for new frames using a filesystem observer.
  - Extract the same features used in training (DBSCAN clustering + derived features) so runtime features match training features.
  - Use heuristics or load trained models (`laying_standing_model.pkl`, `fall_motion_model.pkl`) to create a timeline of posture predictions.
  - Simple detection logic examples: detect a fall when a `laying` prediction follows several (`N`) consecutive `standing` frames.

- Visualizers: `visualizer_basic.py`, `visualizer_with_height.py`, and a few experimental visualizers.
  - These scripts render point clouds and tracks using `matplotlib` (3D), and help tune DBSCAN and feature extraction.
  - They are essential for labeling/debugging: visually verify cluster selection and how height/velocity features behave over time.

### Visualizer scripts
- `visualizer_basic.py`: simple 3D scatter replay of frames with DBSCAN on XY. Draws a cuboid around the largest cluster and displays a red centroid marker. Use this for quick inspection and tuning (interval defaults to 300 ms).
- `visualizer_with_height.py`: builds on the basic visualizer and additionally computes cluster height (Z-range) and displays it near the centroid. Maintains a "ghost" cuboid/height from the last-detected cluster when the current frame has no detection (useful for intermittent frames).

### Images
Project images (flowchart, metrics and example outputs) are included for reference below.

![Architecture flowchart](images/flowchart.jpeg)

![Classifier outcome example](images/classifier_outcome.jpeg)

![Confusion matrix](images/confusion_matrix.png)

![Accuracy metrics (pseudo training)](images/accuracy_metrics_(pseudo_training).jpg)

Hardware used: (Ti AWR6843 AOP)

![Radar hardware](/images/radar.png)

Hardware: Texas Instruments AWR6843 — full datasheet: https://www.ti.com/product/AWR6843

Image note: the radar used for data collection was mounted at approximately 2 meters above the ground; recordings were taken in a classroom environment and metrics/labels are single-person-focused.

## Design notes / lessons learned
- Height-first approach
  - `train.py` shows that static height features (max/mean z, z-range, number of points) are effective for distinguishing standing vs lying in many scenarios.
  - Height-based models are generally robust to short spikes in motion and easier to label from replay data.

- Motion/speed approach
  - `train_speed.py` explores vertical velocity (`vz`) and acceleration features to detect rapid downward motion typical of falls.
  - Motion features are more sensitive to frame-rate, point-cloud density, and noise; they require good temporal alignment and smoothing.
  - In practice the project includes both attempts — height-based models are simpler and more stable, speed-based models can catch dynamic falls but are noisier and need more tuning.

- Recommended: fuse both signals (height + short-term vertical velocity) to reduce false positives and detect a wider class of falls.

## Dependencies
- Python 3.8+ recommended. Typical required packages (install with pip):

```bash
pip install numpy scipy scikit-learn joblib matplotlib opencv-python pyqtgraph PySide2 watchdog
```

Note: the GUI demos use `PySide2` / `pyqtgraph` and OpenGL; ensure those packages are available for full visualization functionality.

## How to run (training and runtime)

1) Train posture (height) classifier:

```bash
python train.py
# => saves: laying_standing_model.pkl (default path printed by script)
```

2) Train motion (speed) classifier (optional):

```bash
python train_speed.py
# => saves: fall_motion_model.pkl
```

3) Runtime classification (watch folder or process replay JSONs):

```bash
# Example: run the watchdog classifier that reads JSONs and applies the posture model
python classifier_rtfa.py --watch-dir path/to/binData --model laying_standing_model.pkl

# Or a speed-based watchdog:
python classifier_rtfa_speed.py --watch-dir path/to/binData --model fall_motion_model.pkl
```

Adjust the script CLI arguments or constants inside the classifier scripts as needed (model paths, detection thresholds, consecutive-frame window sizes).

## How to use the visualizers for debugging
- Use `visualizer*.py` to replay saved JSON frames and inspect point clouds and clusters. Visual inspection helps to:
  - Tune DBSCAN `eps` and `min_samples` so the correct cluster is chosen as the human.
  - Inspect z-height distributions and temporal behavior of `vz`/`az` when a fall occurs.
  - Verify TLV parsing correctness when live data is captured from UART.

## Practical tips
- Ensure runtime feature extraction matches training exactly (same DBSCAN params, same feature formulas). Differences in preprocessing cause model domain shifts.
- If using motion features: smooth `vz` over a short window and consider down-weighting frames with low point counts.
- Use the visualizers during labeling: pick representative replay files from `training_dataset/` and inspect them to confirm labels.
- When tuning DBSCAN, try a few representative frames in the visualizer and inspect the selected cluster.

## Where to look for problems
- Parsing: check the code that reads your replay JSONs or incoming frames — ensure fields like `pointCloud`/`trackData` exist and have the expected structure.
- Runtime-classifier mismatch: compare feature extraction code in `train.py` and `classifier_rtfa.py`.
- GUI/visualizer issues: inspect the visualizer scripts and any demo utilities used for drawing; look for `update`/`updateGraph` functions to trace rendering updates.

## Acknowledgements
This codebase integrates DBSCAN clustering for human isolation, scikit-learn classification, and a demo-driven GUI for inspection and debugging.

