import os, json, glob
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation

DATA_FOLDER = "crouching"
START_FILE = 17
END_FILE   = 69

# Generate filenames explicitly
replay_files = [
    os.path.join(DATA_FOLDER, f"replay_{i}.json")
    for i in range(START_FILE, END_FILE + 1)
    if os.path.exists(os.path.join(DATA_FOLDER, f"replay_{i}.json"))
]

if not replay_files:
    raise FileNotFoundError(f"No replay_*.json files found between {START_FILE} and {END_FILE}")

print(f"Found {len(replay_files)} files ({replay_files[0]} ... {replay_files[-1]})")

# --- Collect all frames ---
all_frames = []

for file in replay_files:
    with open(file) as f:
        data = json.load(f)
    for frame in data.get("data", []):
        frame_data = frame.get("frameData", {})
        points = frame_data.get("pointCloud") or frame_data.get("trackData") or []

        cleaned_points = []
        for p in points:
            if isinstance(p, dict):
                cleaned_points.append((p.get("posX", 0), p.get("posY", 0), p.get("posZ", 0)))
            elif isinstance(p, (list, tuple)) and len(p) >= 3:
                cleaned_points.append(tuple(p[:3]))
        all_frames.append((os.path.basename(file), cleaned_points))

print(f"Loaded {len(all_frames)} total frames from {len(replay_files)} files.")

# --- Plot setup ---
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter([], [], [], s=5)
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")
ax.set_xlim(-3, 3)
ax.set_ylim(0, 6)
ax.set_zlim(0, 2)

def update(frame_idx):
    filename, points = all_frames[frame_idx]
    if points:
        x, y, z = zip(*points)
        sc._offsets3d = (x, y, z)
    else:
        sc._offsets3d = ([], [], [])
    ax.set_title(f"{filename} | Frame {frame_idx+1}/{len(all_frames)} | Points: {len(points)}")
    return sc,

ani = FuncAnimation(fig, update, frames=len(all_frames), interval=0.000001, blit=False, repeat=True)
plt.show()
