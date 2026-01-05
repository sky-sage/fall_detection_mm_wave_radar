import os, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from sklearn.cluster import DBSCAN
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ------------------------------------------------------------
# USER SETTINGS
# ------------------------------------------------------------
DATA_FOLDER = "crouch1"   # folder containing testb_x.json files
FILE_RANGE  = (1, 21)     # adjust to your testb file range
PREFIX      = "testb"

MIN_POINTS = 50           # minimum number of points to classify as human

# ------------------------------------------------------------
# LOAD FRAMES
# ------------------------------------------------------------
def load_frames(folder, prefix, start, end):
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

frames = load_frames(DATA_FOLDER, PREFIX, *FILE_RANGE)
print(f"Loaded {len(frames)} frames.")

# ------------------------------------------------------------
# HELPER: MAKE CUBOID
# ------------------------------------------------------------
def make_cuboid(min_x, max_x, min_y, max_y, min_z, max_z):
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
# STATE FOR GHOST CUBOID
# ------------------------------------------------------------
last_cuboid = None   # (min_x, max_x, min_y, max_y, min_z, max_z)
last_height = None
last_centroid = None

# ------------------------------------------------------------
# FRAME UPDATE
# ------------------------------------------------------------
def update(frame_idx):
    global box_poly, last_cuboid, last_height, last_centroid
    filename, pts = frames[frame_idx]

    # remove old cuboid
    if box_poly is not None:
        try:
            box_poly.remove()
        except:
            pass
        box_poly = None

    # clear previous text
    for artist in ax.texts:
        artist.remove()

    if len(pts) == 0:
        sc._offsets3d = ([], [], [])
        # show ghost cuboid if available
        if last_cuboid is not None:
            faces = make_cuboid(*last_cuboid)
            box_poly = Poly3DCollection(faces, alpha=0.2, facecolor='gray', edgecolor='black')
            ax.add_collection3d(box_poly)
            ax.text(last_centroid[0], last_centroid[1], last_centroid[2]+0.2,
                    f"Height: {last_height:.2f} m (ghost)", color='blue', fontsize=10)
            ax.set_title(f"{filename} | Frame {frame_idx+1}/{len(frames)} | GHOST HUMAN")
        else:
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
        # show ghost cuboid if available
        if last_cuboid is not None:
            faces = make_cuboid(*last_cuboid)
            box_poly = Poly3DCollection(faces, alpha=0.2, facecolor='gray', edgecolor='black')
            ax.add_collection3d(box_poly)
            ax.text(last_centroid[0], last_centroid[1], last_centroid[2]+0.2,
                    f"Height: {last_height:.2f} m (ghost)", color='blue', fontsize=10)
            ax.set_title(f"{filename} | Frame {frame_idx+1}/{len(frames)} | GHOST HUMAN")
        else:
            ax.set_title(f"{filename} | Frame {frame_idx+1}/{len(frames)} | NO HUMAN")
        return sc, human_dot

    largest = max(set(valid), key=list(valid).count)
    cluster_pts = pts[labels == largest]

    if len(cluster_pts) >= MIN_POINTS:
        centroid = cluster_pts.mean(axis=0)
        human_dot.set_data([centroid[0]], [centroid[1]])
        human_dot.set_3d_properties([centroid[2]])

        # compute cuboid bounds
        min_x, min_y, min_z = cluster_pts.min(axis=0)
        max_x, max_y, max_z = cluster_pts.max(axis=0)
        faces = make_cuboid(min_x, max_x, min_y, max_y, min_z, max_z)
        box_poly = Poly3DCollection(faces, alpha=0.2, facecolor='red', edgecolor='black')
        ax.add_collection3d(box_poly)

        # compute height
        height = max_z - min_z
        ax.text(centroid[0], centroid[1], centroid[2]+0.2,
                f"Height: {height:.2f} m", color='blue', fontsize=10)

        # update ghost state
        last_cuboid = (min_x, max_x, min_y, max_y, min_z, max_z)
        last_height = height
        last_centroid = centroid

        ax.set_title(f"{filename} | Frame {frame_idx+1}/{len(frames)} | HUMAN DETECTED ({len(cluster_pts)} pts)")
    else:
        human_dot.set_data([], [])
        human_dot.set_3d_properties([])
        # show ghost cuboid if available
        if last_cuboid is not None:
            faces = make_cuboid(*last_cuboid)
            box_poly = Poly3DCollection(faces, alpha=0.2, facecolor='gray', edgecolor='black')
            ax.add_collection3d(box_poly)
            ax.text(last_centroid[0], last_centroid[1], last_centroid[2]+0.2,
                    f"Height: {last_height:.2f} m (ghost)", color='blue', fontsize=10)
            ax.set_title(f"{filename} | Frame {frame_idx+1}/{len(frames)} | GHOST HUMAN")
        else:
            ax.set_title(f"{filename} | Frame {frame_idx+1}/{len(frames)} | NO HUMAN")

    return sc, human_dot, box_poly

ani = FuncAnimation(fig, update, frames=len(frames), interval=30, blit=False, repeat=True)
plt.show()