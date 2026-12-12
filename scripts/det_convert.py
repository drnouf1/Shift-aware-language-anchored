"""Write the top-30 subset of the 300-proposal detection features in the format of extract.stage_det (feats_det.npz),
so that the submitted detection protocol (run_extra.py) is re-executed on exactly the same proposals."""
import numpy as np
z = np.load('/home/claude/work/cache/feats_det300.npz'); out = {}
for dom in ('aerial', 'ground'):
    P = z[f'{dom}:props']; m = P[:, 7] < 30
    out[f'{dom}:imgs'] = z[f'{dom}:imgs']; out[f'{dom}:props'] = P[m][:, :7]
    out[f'{dom}:geo'] = z[f'{dom}:geo30'][m]; out[f'{dom}:f_rgb'] = z[f'{dom}:f_rgb'][m]; out[f'{dom}:f_dep'] = z[f'{dom}:f_dep'][m]
    print(dom, int(m.sum()), 'proposals')
np.savez_compressed('/home/claude/work/cache/feats_det.npz', **out)
