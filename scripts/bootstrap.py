"""Hierarchical bootstrap (seeds, then test objects within seed) of macro-F1 differences between methods.
Usage: python -I bootstrap.py RUNNER_DIR OUT_JSON"""
import sys, os, json, pickle
import numpy as np
sys.path.insert(0, '/home/claude/work/scripts')
import xplat as X
import runlib as R
from sklearn.metrics import f1_score

RD, OUT = sys.argv[1], sys.argv[2]
bank = R.init()
PAIRS = [('saga', 'wise'), ('saga', 'lp_fused'), ('saga', 'zeroshot'), ('saga', 'teacher'), ('saga', 'src_mlp'),
         ('saga', 'dann'), ('saga', 'coral'), ('saga', 'clip_adapter'), ('saga', 'lp_app'), ('saga', 'saga_deep'),
         ('saga', 'saga_noadmit'), ('saga', 'saga_srcgeo'), ('teacher', 'wise'), ('saga', 'pseudo'), ('saga', 'im')]
B = 10000
out = {}


def mf1(y, p):
    cm = np.bincount(y * X.C + p, minlength=X.C * X.C).reshape(X.C, X.C).astype(float)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    den = 2 * tp + fp + fn
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)))
for dirn in ('aerial>ground', 'ground>aerial'):
    s_dom, t_dom = dirn.split('>')
    te = bank.idx(t_dom, 'test'); y = bank.y[te]
    preds = {}
    for seed in range(5):
        p = f'{RD}/{dirn.replace(">", "2")}_{seed}.pkl'
        if not os.path.exists(p):
            continue
        runners = pickle.load(open(p, 'rb'))
        for m in set(a for pr in PAIRS for a in pr):
            if m in runners:
                l, _ = runners[m].raw(*R.feats(te)); preds.setdefault(m, []).append(l.argmax(1))
    rs = np.random.RandomState(0)
    n = len(y)
    # pre-draw bootstrap indices (shared across pairs for comparability)
    seed_draws = rs.randint(0, 5, size=(B,))
    obj_draws = [rs.randint(0, n, size=n) for _ in range(B)]
    for a, b in PAIRS:
        if a not in preds or b not in preds:
            continue
        pa, pb = preds[a], preds[b]
        k = min(len(pa), len(pb))
        diffs = np.empty(B)
        for i in range(B):
            sd = seed_draws[i] % k; idx = obj_draws[i]
            diffs[i] = mf1(y[idx], pa[sd][idx]) - mf1(y[idx], pb[sd][idx])
        point = np.mean([mf1(y, pa[j]) - mf1(y, pb[j]) for j in range(k)])
        out[f'{dirn}|{a}-{b}'] = dict(mean=float(point), lo=float(np.percentile(diffs, 2.5)), hi=float(np.percentile(diffs, 97.5)),
                                      p_le0=float((diffs <= 0).mean()))
        print(dirn, a, b, {kk: round(vv, 4) for kk, vv in out[f'{dirn}|{a}-{b}'].items()}, flush=True)
json.dump(out, open(OUT, 'w'), indent=1)
