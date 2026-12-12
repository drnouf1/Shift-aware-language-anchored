"""Frozen features (depth, CLIP appearance and depth-shape embeddings, geometric descriptor) for the confirmation
benchmark, computed exactly as for the original benchmark (extract.stage_base).
Usage: python -I extract_confirm.py"""
import sys, os, json, time
import numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/work/scripts')
import extract as E

out = f'{E.CACHE}/feats_confirm.npz'
df = pd.read_csv(f'{E.CACHE}/confirm_objects.csv'); ctx = json.load(open(f'{E.CACHE}/confirm_images.json'))
ids, G, OK = [], [], []
R, Dp = E.Stream(), E.Stream()
t = time.time()
for k, (p, g) in enumerate(df.groupby('img')):
    rgb = E.load_rgb(p); H, W = rgb.shape[:2]
    D = E.upsample_depth(E.get_depth(p, rgb), H, W)
    boxes = g[['x', 'y', 'w', 'h']].values.tolist()
    ri, di, geo, ok = E.features_for_image(rgb, D, boxes, ctx[p])
    R.add(ri); Dp.add(di); G.append(geo); OK += ok; ids += g['obj_id'].tolist()
    if k % 200 == 0:
        print(f'confirm imgs {k} objs {len(ids)} {time.time() - t:.0f}s', flush=True)
np.savez_compressed(out, obj_id=np.array(ids), f_rgb=R.result().astype(np.float16), f_dep=Dp.result().astype(np.float16),
                    geo=np.concatenate(G), ok=np.array(OK))
print('confirm done', time.time() - t, flush=True)
