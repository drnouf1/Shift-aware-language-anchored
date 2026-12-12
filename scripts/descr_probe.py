"""Within- and cross-platform linear probes for subsets of the geometric modality (what the descriptor, sigma and the
2D box geometry carry). Usage: python -I descr_probe.py OUT_JSON"""
import sys, json
import numpy as np
sys.path.insert(0, '/home/claude/work/scripts')
import xplat as X
import revlib as V
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
bank = X.Bank()
SETS = {'d': lambda i: bank.d[i], 'g': lambda i: bank.g[i], 'g_nosigma': lambda i: bank.g[i][:, V.NOSIGMA],
        'g2d': lambda i: bank.g[i][:, V.G2D], 'gdepth': lambda i: bank.g[i][:, V.GDEPTH], 'sigma': lambda i: bank.g[i][:, [7]],
        'd+g': lambda i: np.hstack([bank.d[i], bank.g[i]]), 'd+g_nosigma': lambda i: np.hstack([bank.d[i], bank.g[i][:, V.NOSIGMA]]),
        'd+g2d': lambda i: np.hstack([bank.d[i], bank.g[i][:, V.G2D]])}
out = {}
for name, f in SETS.items():
    for s in ('aerial', 'ground'):
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(f(bank.idx(s, 'train')), bank.y[bank.idx(s, 'train')])
        for t in ('aerial', 'ground'):
            te = bank.idx(t, 'test'); pr = clf.predict(f(te))
            out[f'{name}|{s}->{t}'] = float(f1_score(bank.y[te], pr, average='macro'))
    print(name, {k.split('|')[1]: round(100 * v, 1) for k, v in out.items() if k.startswith(name + '|')}, flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=0)
