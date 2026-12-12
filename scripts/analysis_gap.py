"""Characterise the aerial-ground platform gap per modality (proxy A-distance, linear-probe transfer matrix,
zero-shot CLIP accuracy, object-scale statistics). Usage: python -I analysis_gap.py OUT_JSON"""
import sys, json
import numpy as np
sys.path.insert(0, '/home/claude/work/scripts')
import xplat as X
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

bank = X.Bank()
out = {}
MODS = {'appearance': lambda i: bank.a[i], 'depth_embedding': lambda i: bank.d[i], 'geometry_descriptor': lambda i: bank.g[i],
        'geometry_raw': lambda i: bank.g_raw[i],
        'depth+descriptor': lambda i: np.hstack([bank.d[i], bank.g[i]]), 'all': lambda i: np.hstack([bank.a[i], bank.d[i], bank.g[i]])}
rs = np.random.RandomState(0)
# proxy A-distance (domain separability) using balanced samples, train split -> test split
pad = {}
for name, f in MODS.items():
    tr_a, tr_g = bank.idx('aerial', 'train'), bank.idx('ground', 'train')
    te_a, te_g = bank.idx('aerial', 'test'), bank.idx('ground', 'test')
    n = min(len(tr_a), len(tr_g)); tr_a = rs.choice(tr_a, n, False); tr_g = rs.choice(tr_g, n, False)
    m = min(len(te_a), len(te_g)); te_a = rs.choice(te_a, m, False); te_g = rs.choice(te_g, m, False)
    Xtr = np.vstack([f(tr_a), f(tr_g)]); ytr = np.r_[np.zeros(n), np.ones(n)]
    Xte = np.vstack([f(te_a), f(te_g)]); yte = np.r_[np.zeros(m), np.ones(m)]
    clf = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, ytr)
    err = 1 - clf.score(Xte, yte)
    pad[name] = dict(err=float(err), pad=float(2 * (1 - 2 * err)))
out['proxy_a_distance'] = pad
# linear-probe transfer matrix (macro-F1), per modality and direction
tm = {}
for name, f in MODS.items():
    if name == 'geometry_raw':
        continue
    r = {}
    for s in ('aerial', 'ground'):
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(f(bank.idx(s, 'train')), bank.y[bank.idx(s, 'train')])
        for t in ('aerial', 'ground'):
            te = bank.idx(t, 'test'); pr = clf.predict(f(te))
            r[f'{s}->{t}'] = dict(acc=float((pr == bank.y[te]).mean()), f1=float(f1_score(bank.y[te], pr, average='macro')))
    tm[name] = r
out['transfer_matrix'] = tm
# zero-shot CLIP with language anchors
zs = {}
for dom in ('aerial', 'ground', 'aerial_ext', 'ground_ext'):
    te = bank.idx(dom, 'test'); pr = (bank.a[te] @ bank.text.T).argmax(1)
    labels = sorted(set(bank.y[te].tolist()))
    zs[dom] = dict(acc=float((pr == bank.y[te]).mean()), f1=float(f1_score(bank.y[te], pr, average='macro', labels=labels)))
out['zeroshot'] = zs
# object scale statistics
df = bank.df
st = {}
for dom in ('aerial', 'ground', 'aerial_ext', 'ground_ext'):
    d = df[df.domain == dom]
    side = np.sqrt(d.w * d.h)
    st[dom] = dict(n=int(len(d)), images=int(d.img.nunique()), median_side=float(np.median(side)),
                   q25=float(np.percentile(side, 25)), q75=float(np.percentile(side, 75)),
                   per_class={c: int((d.cls == c).sum()) for c in X.CLASSES})
out['scale'] = st
json.dump(out, open(sys.argv[1], 'w'), indent=1)
print(json.dumps({k: out[k] for k in ('proxy_a_distance', 'zeroshot')}, indent=1))
for k, v in tm.items():
    print(k, {d: round(x['f1'], 3) for d, x in v.items()})
