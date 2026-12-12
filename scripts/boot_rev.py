"""Paired cluster bootstrap of macro-F1 differences (revision; replaces the object-level hierarchical bootstrap).
Each replicate draws one of the five seeds and then resamples whole clusters with replacement: images (primary) or
acquisition sequences (VisDrone sequence / KITTI raw drive). Both methods are evaluated on the same resampled objects.
Usage: python -I boot_rev.py PREDS_NPZ(comma) OUT_JSON"""
import sys, json
import numpy as np
sys.path.insert(0, '/home/claude/work/scripts')
import xplat as X
import revlib as V
import bench_io as B

PP, OUT = sys.argv[1], sys.argv[2]
P = {}
for f in PP.split(','):
    P.update(dict(np.load(f)))
bank = X.Bank()
conf = None
try:
    conf = V.Confirm(bank)
except Exception as e:
    print('no confirmation features', e)
NB = 10000
C = X.C
PAIRS = {
    'aerial>ground': ['wise', 'lp_fused', 'zeroshot', 'lp_app', 'teacher', 'src_mlp', 'dann', 'coral', 'pseudo', 'im', 'clip_adapter',
                      'saga_deep', 'saga_noadmit', 'saga_srcgeo',
                      'wise_t', 'lp_fused_t', 'lp_app_t', 'src_mlp_t', 'dann_t', 'coral_t', 'pseudo_t', 'im_t', 'clip_adapter_t',
                      'transclip_zs', 'transclip_zs_t', 'transclip_wise', 'tda', 'tda_t', 'mt_adv', 'mt_adv_t', 'xview', 'xview_t'],
}
PAIRS['ground>aerial'] = PAIRS['aerial>ground']
REFS = ['saga', 'saga_kappa']


def eval_sets(dirn):
    s_dom, t_dom = dirn.split('>')
    te = bank.idx(t_dom, 'test')
    out = {'target': (bank.y[te], bank.df.iloc[te], list(range(C)))}
    if conf is not None:
        for cd in V.CONF_OF[dirn]:
            S = conf.sets[cd]; out[cd] = (S['y'], S['df'], S['labels'])
    return out


def cluster_cms(y, pred, gid):
    ug, inv = np.unique(gid, return_inverse=True)
    cms = np.zeros((len(ug), C * C))
    np.add.at(cms, inv, np.eye(C * C)[y * C + pred])
    return cms


out = {}
for dirn in ('aerial>ground', 'ground>aerial'):
    for tag, (y, df, labels) in eval_sets(dirn).items():
        levels = {'image': df['img'].values}
        if tag in ('target', 'aerial_conf', 'ground_conf'):
            levels['sequence'] = B.group_ids(df, 'sequence')
        methods = sorted(set(k.split('|')[1] for k in P if k.startswith(dirn + '|') and k.endswith('|' + tag)))
        preds = {}
        for m in methods:
            ps = [P[f'{dirn}|{m}|{s}|{tag}'].argmax(1) for s in range(5) if f'{dirn}|{m}|{s}|{tag}' in P]
            if len(ps) == 5:
                preds[m] = ps
        for lvl, gid in levels.items():
            ug = np.unique(gid); n = len(ug)
            rs = np.random.RandomState(0)
            seed_draws = rs.randint(0, 5, NB)
            counts = np.stack([np.bincount(rs.randint(0, n, n), minlength=n) for _ in range(NB)])
            CM = {m: [cluster_cms(y, p, gid) for p in ps] for m, ps in preds.items()}
            def f1s(m):
                vals = np.empty(NB)
                for s in range(5):
                    sel = seed_draws == s
                    cm = counts[sel] @ CM[m][s]
                    cm = cm.reshape(-1, C, C)
                    tp = np.einsum('bii->bi', cm); fp = cm.sum(1) - tp; fn = cm.sum(2) - tp
                    den = 2 * tp + fp + fn
                    f = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)[:, labels]
                    vals[sel] = f.mean(1)
                return vals
            cache = {}
            for ref in REFS:
                if ref not in preds:
                    continue
                if ref not in cache:
                    cache[ref] = f1s(ref)
                for comp in PAIRS[dirn] + [r for r in REFS if r != ref]:
                    if comp not in preds:
                        continue
                    if comp not in cache:
                        cache[comp] = f1s(comp)
                    diffs = cache[ref] - cache[comp]
                    point = float(np.mean([V.mf1_from_cm(V.cm_of(y, a), labels) - V.mf1_from_cm(V.cm_of(y, b), labels)
                                           for a, b in zip(preds[ref], preds[comp])]))
                    out[f'{dirn}|{tag}|{lvl}|{ref}-{comp}'] = dict(mean=point, lo=float(np.percentile(diffs, 2.5)),
                                                                   hi=float(np.percentile(diffs, 97.5)),
                                                                   p_le0=float((diffs <= 0).mean()), n_clusters=int(n))
            print(dirn, tag, lvl, n, 'clusters', {k.split('|')[-1]: (round(100 * v['mean'], 2), round(100 * v['lo'], 2), round(100 * v['hi'], 2))
                                                  for k, v in out.items() if k.startswith(f'{dirn}|{tag}|{lvl}|saga-') and
                                                  k.split('|')[-1] in ('saga-wise', 'saga-lp_fused', 'saga-teacher', 'saga-saga_noadmit')}, flush=True)
json.dump(out, open(OUT, 'w'), indent=0)
