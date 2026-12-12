"""Finish the robustness stage (coupled degradations) from the partial file, then run the detection stage."""
import sys, time, json, os
import numpy as np
sys.path.insert(0, '/home/claude/work/scripts')
import extract as E
out = f'{E.CACHE}/feats_robust.npz'
res = dict(np.load(out + '.partial.npz'))
sub = E.robust_subset(); ctx = json.load(open(f'{E.CACHE}/images.json'))
t = time.time()
for (kind, sev) in E.COUPLED:
    name = f'coupled:{kind}:{sev}'
    if name + ':ids' in res:
        continue
    R, Dp, G, ids = E.Stream(), E.Stream(), [], []
    for p, g in sub.groupby('img'):
        seed = int(E.key(p)[:6], 16) + 1000 * sev
        rgb = E.load_rgb(p); H, W = rgb.shape[:2]
        rgb = E.rgb_corrupt(rgb, kind, sev, seed)
        D = E.upsample_depth(E.run_depth(rgb), H, W)
        boxes = g[['x', 'y', 'w', 'h']].values.tolist()
        ri, di, geo, ok = E.features_for_image(rgb, D, boxes, ctx[p])
        R.add(ri); Dp.add(di); G.append(geo); ids += g['obj_id'].tolist()
    res[name + ':ids'] = np.array(ids); res[name + ':geo'] = np.concatenate(G)
    res[name + ':f_rgb'] = R.result().astype(np.float16); res[name + ':f_dep'] = Dp.result().astype(np.float16)
    np.savez_compressed(out + '.partial.npz', **res)
    print(f'robust {name} done {time.time() - t:.0f}s', flush=True)
np.savez_compressed(out, **res)
print('robust done', flush=True)
E.stage_det()
