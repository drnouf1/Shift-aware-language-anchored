"""Figure: example objects of the five harmonised classes on both platforms (RGB crop + monocular-depth crop)."""
import sys, json, hashlib
import numpy as np, pandas as pd, cv2
sys.path.insert(0, '/home/claude/work/scripts')
import mstyle; mstyle.apply()
import matplotlib.pyplot as plt
from extract import square_crop, load_rgb, upsample_depth, key, CACHE

OUT = sys.argv[1]
df = pd.read_csv(f'{CACHE}/objects.csv')
CL = ['person', 'car', 'van', 'truck', 'two-wheeler']
rs = np.random.RandomState(3)
fig, axes = plt.subplots(4, 5, figsize=(7.2, 6.0))
for r, (dom, title) in enumerate([('aerial', 'UAV (VisDrone)'), ('ground', 'Ground vehicle (KITTI)')]):
    for c, cls in enumerate(CL):
        d = df[(df.domain == dom) & (df.split == 'test') & (df.cls == cls)]
        side = np.minimum(d.w, d.h)
        cand = d[(side > side.quantile(0.55)) & (side < side.quantile(0.9))]
        row = cand.iloc[rs.randint(len(cand))]
        rgb = load_rgb(row.img); H, W = rgb.shape[:2]
        D = upsample_depth(np.load(f'{CACHE}/depth/{key(row.img)}.npy').astype(np.float32), H, W)
        crop = square_crop(rgb, row.x, row.y, row.w, row.h, scale=1.6, min_side=40)
        dcrop = square_crop(D, row.x, row.y, row.w, row.h, scale=1.6, min_side=40)
        crop = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_CUBIC)
        dcrop = cv2.resize(dcrop, (128, 128), interpolation=cv2.INTER_LINEAR)
        ax = axes[2 * r, c]; ax.imshow(crop); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        s = 128 / (max(row.w, row.h) * 1.6 if max(row.w, row.h) * 1.6 > 40 else 40)
        bw, bh = row.w * s, row.h * s
        ax.add_patch(plt.Rectangle((64 - bw / 2, 64 - bh / 2), bw, bh, fill=False, ec='#EDB120', lw=1.2))
        if r == 0:
            ax.set_title(cls, fontsize=9)
        ax.set_xlabel(f'{int(row.w)}x{int(row.h)} px', fontsize=7, labelpad=1)
        ax2 = axes[2 * r + 1, c]; ax2.imshow(dcrop, cmap=mstyle.PARULA, vmin=0, vmax=1)
        ax2.set_xticks([]); ax2.set_yticks([]); ax2.grid(False)
        if c == 0:
            ax.set_ylabel(f'{title}\nRGB', fontsize=8); ax2.set_ylabel('depth', fontsize=8)
        for a in (ax, ax2):
            for s_ in a.spines.values():
                s_.set_linewidth(0.6)
fig.subplots_adjust(wspace=0.06, hspace=0.32)
mstyle.save(fig, OUT)
print('saved', OUT)
