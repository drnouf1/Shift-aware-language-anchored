"""Select, for every baseline and direction, the configuration with the highest mean macro-F1 on the labelled target
calibration splits of seeds 0 and 1 (ties: first in grid order). Usage: python -I select_tuned.py TUNE_JSON(comma) OUT_JSON"""
import sys, json
import numpy as np
R = {}
for f in sys.argv[1].split(','):
    R.update(json.load(open(f)))
DEFAULT = {'lp_app': dict(C=1.0), 'lp_fused': dict(C=1.0), 'wise': dict(C=1.0, w=0.5), 'clip_adapter': dict(alpha=0.2, epochs=30),
           'src_mlp': dict(epochs=30, wd=1e-4), 'dann': dict(adv_w=1.0, lr=1e-3), 'coral': dict(coral_w=1.0, lr=1e-3),
           'pseudo': dict(pl_thr=0.9, pl_w=1.0), 'im': dict(im_w=0.3, lr=1e-3), 'transclip_zs': dict(lam=1.0, n_neighbors=3),
           'tda': dict(alpha=2.0, beta=5.0, neg=True), 'mt_adv': dict(thr=0.8, adv_w=0.1), 'xview': dict(lam_con=0.5, thr=0.8)}
groups = {}
for k, v in R.items():
    d, m, ci, s = k.split('|')
    groups.setdefault((d, m), {}).setdefault(int(ci), []).append((v['f1'], v['cfg']))
out = {}
for (d, m), cfgs in groups.items():
    scores = {ci: (np.mean([x[0] for x in L]), L[0][1], len(L)) for ci, L in cfgs.items()}
    best = max(sorted(scores), key=lambda ci: scores[ci][0])
    dflt = [ci for ci in scores if scores[ci][1] == DEFAULT[m]]
    out[f'{d}|{m}'] = dict(cfg=scores[best][1], f1_dev=float(scores[best][0]), n_cfg=len(scores),
                          default_cfg=DEFAULT[m], default_f1_dev=float(scores[dflt[0]][0]) if dflt else None,
                          grid=[dict(cfg=scores[ci][1], f1_dev=float(scores[ci][0])) for ci in sorted(scores)])
    print(f'{d:14s} {m:13s} best {scores[best][1]} dev {scores[best][0]:.4f} | default dev {out[f"{d}|{m}"]["default_f1_dev"]}')
json.dump(out, open(sys.argv[2], 'w'), indent=1)
