
import numpy as np
import matplotlib.pyplot as plt
import os
from collections import deque


# 1) Main Setting

LATTICE_X = 180           # number of cells in x
LATTICE_Y = 180           # number of cells in y
N_INITIAL_GRAINS = 10     # how many different grain IDs at start
N_STEPS = 120             # total Monte Carlo steps
SAVE_EVERY = 5            # save image every N steps
COPY_PROB = 0.5           # probability to copy neighbor (controls growth speed)
TEMPERATURE = 0.1         # lower = less random, smoother growth
OUTPUT_DIR = "grain_growth_pro"
RNG_SEED = 7
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))   
OUTPUT_DIR = os.path.join(BASE_DIR, "grain_growth_pro")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# INITIAL LATTICE


lattice = np.random.randint(
    low=0,
    high=N_INITIAL_GRAINS,
    size=(LATTICE_X, LATTICE_Y)
)

#additional Function

def pick_random_neighbor(i, j):

    direction = np.random.randint(4)
    if direction == 0:      # up
        return i, (j - 1) % LATTICE_Y
    elif direction == 1:    # down
        return i, (j + 1) % LATTICE_Y
    elif direction == 2:    # left
        return (i - 1) % LATTICE_X, j
    else:                   # right
        return (i + 1) % LATTICE_X, j


def local_energy(arr, i, j):
   
    my_id = arr[i, j]
    E = 0
    # up
    if arr[i, (j - 1) % LATTICE_Y] != my_id:
        E += 1
    # down
    if arr[i, (j + 1) % LATTICE_Y] != my_id:
        E += 1
    # left
    if arr[(i - 1) % LATTICE_X, j] != my_id:
        E += 1
    # right
    if arr[(i + 1) % LATTICE_X, j] != my_id:
        E += 1
    return E


def detect_boundaries(arr):
    
    mask = np.zeros_like(arr, dtype=bool)
    for i in range(LATTICE_X):
        for j in range(LATTICE_Y):
            # compare with right
            if arr[i, j] != arr[(i + 1) % LATTICE_X, j]:
                mask[i, j] = True
                mask[(i + 1) % LATTICE_X, j] = True
            # compare with down
            if arr[i, j] != arr[i, (j + 1) % LATTICE_Y]:
                mask[i, j] = True
                mask[i, (j + 1) % LATTICE_Y] = True
    return mask


def label_grains(arr):
    
    visited = np.zeros_like(arr, dtype=bool)
    labels = -np.ones_like(arr, dtype=int)
    label_id = 0
    sizes = {}

    for i in range(LATTICE_X):
        for j in range(LATTICE_Y):
            if not visited[i, j]:
                base_val = arr[i, j]
                q = deque()
                q.append((i, j))
                visited[i, j] = True
                labels[i, j] = label_id
                area = 0

                while q:
                    x, y = q.popleft()
                    area += 1
                    # 4 neighbors
                    for (xx, yy) in [((x - 1) % LATTICE_X, y),
                                     ((x + 1) % LATTICE_X, y),
                                     (x, (y - 1) % LATTICE_Y),
                                     (x, (y + 1) % LATTICE_Y)]:
                        if not visited[xx, yy] and arr[xx, yy] == base_val:
                            visited[xx, yy] = True
                            labels[xx, yy] = label_id
                            q.append((xx, yy))

                sizes[label_id] = area
                label_id += 1

    return labels, sizes


def save_lattice_image(arr, step, avg_size=None):
    
    plt.figure(figsize=(5.3, 5.3))
    plt.imshow(arr.T, origin="lower", cmap="nipy_spectral", interpolation="nearest")

    # overlay boundaries
    bmask = detect_boundaries(arr)
    plt.contour(bmask.T, levels=[0.5], colors="black", linewidths=0.35)

    title = f"Grain Growth - step {step}"
    if avg_size is not None:
        title += f"\nAvg grain size: {avg_size:.1f} px"
    plt.title(title, fontsize=11)
    plt.axis("off")
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, f"step_{step:04d}.png")
    plt.savefig(out_path, dpi=220)
    plt.close()
    return out_path

 #MAIN SIMULATION LOOP

saved_frames = []
steps_record = []
avg_size_record = []

for step in range(1, N_STEPS + 1):
    new_lattice = lattice.copy()

  
    for _ in range(LATTICE_X * LATTICE_Y):
        i = np.random.randint(0, LATTICE_X)
        j = np.random.randint(0, LATTICE_Y)

        # energy before
        E_old = local_energy(new_lattice, i, j)

        # propose change
        ni, nj = pick_random_neighbor(i, j)
        old_val = new_lattice[i, j]
        new_val = new_lattice[ni, nj]

        if np.random.rand() < COPY_PROB:
            new_lattice[i, j] = new_val
            E_new = local_energy(new_lattice, i, j)
            dE = E_new - E_old

            if dE > 0:
                # Metropolis 
                if np.random.rand() > np.exp(-dE / TEMPERATURE):
                    # reject
                    new_lattice[i, j] = old_val

    lattice = new_lattice

  
    if step % SAVE_EVERY == 0 or step == 1 or step == N_STEPS:
        labels, sizes = label_grains(lattice)
        mean_size = float(np.mean(list(sizes.values())))
        steps_record.append(step)
        avg_size_record.append(mean_size)

        img_path = save_lattice_image(lattice, step, avg_size=mean_size)
        saved_frames.append(img_path)

        print(f"✅ step {step} | avg grain size = {mean_size:.2f} px | saved: {img_path}")

csv_path = os.path.join(OUTPUT_DIR, "grain_size_evolution.csv")
with open(csv_path, "w") as f:
    f.write("step,avg_grain_size_px\n")
    for s, a in zip(steps_record, avg_size_record):
        f.write(f"{s},{a}\n")
print(f"📄 CSV saved at: {csv_path}")


try:
    import imageio.v2 as imageio
    gif_frames = [imageio.imread(f) for f in saved_frames]
    gif_path = os.path.join(OUTPUT_DIR, "grain_growth.gif")
    imageio.mimsave(gif_path, gif_frames, fps=4)
    print(f"🎞 GIF saved at: {gif_path}")
except ImportError:
    print("⚠ imageio not installed → skipping GIF. Run: pip install imageio")
