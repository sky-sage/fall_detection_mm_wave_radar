import os, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from sklearn.cluster import DBSCAN
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ------------------------------------------------------------
# USER SETTINGS
# ------------------------------------------------------------
CROUCH1_FOLDER = "crouch1/"   # contains test_x.json files
CROUCH2_FOLDER = "crouch1/"   # contains testb_x.json files

CROUCH1_RANGE = (1, 15)      # crouch1/test_1.json → crouch1/test_15.json
CROUCH2_RANGE = (1, 21)      # crouch2/testb_1.json → crouch2/testb_21.json

MIN_POINTS = 50              # minimum number of points to classify as human

# ------------------------------------------------------------
# LOAD FRAMES
# ------------------------------------------------------------
def load_frames(folder, start, end, prefix="test"):
    frames = []
    for i in range(start, end+1):
        path = os.path.join(folder, f"{prefix}_{i}.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            data = json.load(f)
        for frame in data.get("data", []):
            pts = []
            pc = frame["frameData"].get("pointCloud") or frame["frameData"].get("trackData") or []
            for p in pc:
                if isinstance(p, dict):
                    pts.append([p.get("posX",0), p.get("posY",0), p.get("posZ",0)])
                elif isinstance(p, (list,tuple)) and len(p)>=3:
                    pts.append([p[0],p[1],p[2]])
            frames.append((os.path.basename(path), np.array(pts)))
    return frames

crouch1_frames = load_frames(CROUCH1_FOLDER, *CROUCH1_RANGE, prefix="test")
crouch2_frames = load_frames(CROUCH2_FOLDER, *CROUCH2_RANGE, prefix="testb")

frames = crouch1_frames + crouch2_frames
print(f"Loaded {len(frames)} frames.")

# ------------------------------------------------------------
# HELPER: MAKE CUBOID
# ------------------------------------------------------------
def make_cuboid(pts):
    if len(pts) == 0:
        return None
    min_x, min_y, min_z = pts.min(axis=0)
    max_x, max_y, max_z = pts.max(axis=0)
    faces = [
        [(min_x,min_y,min_z),(max_x,min_y,min_z),(max_x,max_y,min_z),(min_x,max_y,min_z)],
        [(min_x,min_y,max_z),(max_x,min_y,max_z),(max_x,max_y,max_z),(min_x,max_y,max_z)],
        [(min_x,min_y,min_z),(min_x,max_y,min_z),(min_x,max_y,max_z),(min_x,min_y,max_z)],
        [(max_x,min_y,min_z),(max_x,max_y,min_z),(max_x,max_y,max_z),(max_x,min_y,max_z)],
        [(min_x,min_y,min_z),(max_x,min_y,min_z),(max_x,min_y,max_z),(min_x,min_y,max_z)],
        [(min_x,max_y,min_z),(max_x,max_y,min_z),(max_x,max_y,max_z),(min_x,max_y,max_z)]
    ]
    return faces

# ------------------------------------------------------------
# MATPLOTLIB SETUP
# ------------------------------------------------------------
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter([], [], [], s=5)
human_dot, = ax.plot([], [], [], 'ro', markersize=8)  # red dot for human centroid
box_poly = None

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")
ax.set_xlim(-3, 3)
ax.set_ylim(0, 6)
ax.set_zlim(0, 2)

# ------------------------------------------------------------
# FRAME UPDATE
# ------------------------------------------------------------
def update(frame_idx):
    global box_poly
    filename, pts = frames[frame_idx]

    # remove old cuboid
    if box_poly is not None:
        try:
            box_poly.remove()
        except:
            pass
        box_poly = None

    if len(pts) == 0:
        sc._offsets3d = ([], [], [])
        human_dot.set_data([], [])
        human_dot.set_3d_properties([])
        ax.set_title(f"{filename} | Frame {frame_idx+1}/{len(frames)} | EMPTY")
        return sc, human_dot

    # scatter all points
    sc._offsets3d = (pts[:,0], pts[:,1], pts[:,2])

    # DBSCAN clustering
    db = DBSCAN(eps=0.25, min_samples=10).fit(pts[:,:2])  # cluster on XY
    labels = db.labels_

    valid = labels[labels != -1]
    if len(valid) == 0:
        human_dot.set_data([], [])
        human_dot.set_3d_properties([])
        ax.set_title(f"{filename} | Frame {frame_idx+1}/{len(frames)} | NO HUMAN")
        return sc, human_dot

    largest = max(set(valid), key=list(valid).count)
    cluster_pts = pts[labels == largest]

    if len(cluster_pts) >= MIN_POINTS:
        centroid = cluster_pts.mean(axis=0)
        human_dot.set_data([centroid[0]], [centroid[1]])
        human_dot.set_3d_properties([centroid[2]])

        # draw cuboid around cluster
        faces = make_cuboid(cluster_pts)
        if faces is not None:
            box_poly = Poly3DCollection(faces, alpha=0.2, facecolor='red', edgecolor='black')
            ax.add_collection3d(box_poly)

        ax.set_title(f"{filename} | Frame {frame_idx+1}/{len(frames)} | HUMAN DETECTED ({len(cluster_pts)} pts)")
    else:
        human_dot.set_data([], [])
        human_dot.set_3d_properties([])
        ax.set_title(f"{filename} | Frame {frame_idx+1}/{len(frames)} | NO HUMAN")

    return sc, human_dot, box_poly

ani = FuncAnimation(fig, update, frames=len(frames), interval=30, blit=False, repeat=True)
plt.show()