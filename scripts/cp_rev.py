"""Conformal analyses for the revision.
(1) Exchangeable image-level protocol: the images of an evaluation set are split at random into calibration and test
    images; one object is drawn from each of k calibration images; the split-conformal threshold is computed from
    these k scores only; coverage is measured on one random object per test image (the quantity covered by the
    finite-sample guarantee) and on all objects of the test images. 200 random splits per seed.
    Applied to the confirmation sets (scoring functions frozen before these data were drawn) and, for comparison,
    to the original target test sets.
(2) Weighted conformal prediction under different weight-estimation settings (feature space of the domain classifier,
    regularisation), with effective sample size and weight saturation, for SAGA and the zero-shot ensemble.
Usage: python -I cp_rev.py PREDS_NPZ(comma) OUT_JSON"""
import sys, json, math
import numpy as np
from scipy import stats
sys.path.insert(0, '/home/claude/work/scripts')
import xplat as X
import revlib as V
from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from sklearn.decomposition import PCA

PP, OUT = sys.argv[1], sys.argv[2]
P = {}
for f in PP.split(','):
    P.update(dict(np.load(f)))
bank = X.Bank()
conf = V.Confirm(bank)
METHODS = ['zeroshot', 'wise', 'wise_t', 'lp_fused', 'src_mlp', 'coral', 'clip_adapter', 'transclip_zs', 'tda', 'teacher', 'saga', 'saga_kappa']
KS = (20, 50, 100)
NREP = 200
res = {}


def thr_of(scores, alpha):
    n = len(scores); k = int(math.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else np.sort(scores)[k - 1]


def exch(lp, y, img, seed, alpha):
    ug, inv = np.unique(img, return_inverse=True)
    members = [np.where(inv == j)[0] for j in range(len(ug))]
    out = {k: dict(cov1=[], covall=[], size=[]) for k in KS}
    for r in range(NREP):
        rs = np.random.RandomState(100000 + 1000 * seed + r)
        perm = rs.permutation(len(ug)); half = len(ug) // 2
        cal_imgs, te_imgs = perm[:half], perm[half:]
        cal_obj = np.array([rs.choice(members[j]) for j in cal_imgs])
        te1 = np.array([rs.choice(members[j]) for j in te_imgs])
        teall = np.concatenate([members[j] for j in te_imgs])
        sc_cal = 1 - np.exp(lp[cal_obj, y[cal_obj]])
        for k in KS:
            if k > len(cal_obj):
                continue
            q = thr_of(sc_cal[:k], alpha)
            sets = (1 - np.exp(lp)) <= q
            out[k]['cov1'].append(float(sets[te1, y[te1]].mean()))
            out[k]['covall'].append(float(sets[teall, y[teall]].mean()))
            out[k]['size'].append(float(sets[teall].sum(1).mean()))
    return out


for dirn in ('aerial>ground', 'ground>aerial'):
    s_dom, t_dom = dirn.split('>')
    te = bank.idx(t_dom, 'test')
    evsets = {'target': (bank.y[te], bank.df['img'].values[te])}
    for cd in V.CONF_OF[dirn]:
        evsets[cd] = (conf.sets[cd]['y'], conf.sets[cd]['img'])
    for tag, (y, img) in evsets.items():
        for m in METHODS:
            for alpha in (0.1, 0.05):
                agg = {k: dict(cov1=[], covall=[], size=[]) for k in KS}
                for s in range(5):
                    key = f'{dirn}|{m}|{s}|{tag}'
                    if key not in P:
                        continue
                    o = exch(P[key].astype(np.float64), y, img, s, alpha)
                    for k in KS:
                        for f in ('cov1', 'covall', 'size'):
                            agg[k][f] += o[k][f]
                for k in KS:
                    if not agg[k]['cov1']:
                        continue
                    l = int(math.floor((k + 1) * alpha))
                    res[f'exch|{dirn}|{tag}|{m}|{alpha}|{k}'] = dict(
                        cov1=float(np.mean(agg[k]['cov1'])), cov1_p05=float(np.percentile(agg[k]['cov1'], 5)),
                        covall=float(np.mean(agg[k]['covall'])), covall_p05=float(np.percentile(agg[k]['covall'], 5)),
                        size=float(np.mean(agg[k]['size'])), n=len(agg[k]['cov1']),
                        theory_mean=1 - l / (k + 1), theory_p05=float(stats.beta.ppf(0.05, k + 1 - l, l)) if l > 0 else 1.0)
        print(dirn, tag, {m: round(res.get(f'exch|{dirn}|{tag}|{m}|0.1|50', {}).get('cov1', float('nan')), 3) for m in METHODS}, flush=True)

# ------------------------------------------------------------------------------- weighted conformal settings
SPACES = ['ad_fixed', 'ad_cv', 'adg_cv', 'pca32_cv', 'pca8_cv', 'pca2_cv', 'g_cv', 'post_cv']
for dirn in ('aerial>ground', 'ground>aerial'):
    s_dom, t_dom = dirn.split('>')
    cal, te = bank.idx(s_dom, 'cal'), bank.idx(t_dom, 'test')
    yc, yt = bank.y[cal], bank.y[te]
    for s in range(5):
        rs = np.random.RandomState(500 + s); perm = rs.permutation(len(te)); halves = [perm[::2], perm[1::2]]
        pairs = [(halves[0], halves[1]), (halves[1], halves[0])]
        for m in ('saga', 'wise'):
            kc, kt = f'{dirn}|{m}|{s}|scal', f'{dirn}|{m}|{s}|target'
            if kc not in P:
                continue
            lpc, lpt = P[kc].astype(np.float64), P[kt].astype(np.float64)
            for sp in SPACES:
                def feat(idx_c, idx_t):
                    if sp.startswith('adg'):
                        return np.hstack([bank.a[idx_c], bank.d[idx_c], bank.g[idx_c]]), np.hstack([bank.a[idx_t], bank.d[idx_t], bank.g[idx_t]])
                    if sp.startswith('g_'):
                        return bank.g[idx_c], bank.g[idx_t]
                    if sp.startswith('post'):
                        return lpc, lpt
                    return np.hstack([bank.a[idx_c], bank.d[idx_c]]), np.hstack([bank.a[idx_t], bank.d[idx_t]])
                Xc, Xt = feat(cal, te)
                for alpha in (0.1,):
                    agg = dict(coverage=0.0, size=0.0, full=0.0); diag = []
                    for hf, he in pairs:
                        Xf, Xe = Xc, Xt
                        if sp.startswith('pca'):
                            kdim = int(sp[3:].split('_')[0])
                            pca = PCA(kdim, random_state=s).fit(np.vstack([Xc, Xt[hf]]))
                            Xf, Xe = pca.transform(Xc), pca.transform(Xt)
                        Xd = np.vstack([Xf, Xe[hf]]); lab = np.r_[np.zeros(len(Xf)), np.ones(len(hf))]
                        if sp == 'ad_fixed':
                            clf = LogisticRegression(C=0.1, max_iter=3000, random_state=s).fit(Xd, lab)
                        else:
                            clf = LogisticRegressionCV(Cs=[0.01, 0.1, 1.0, 10.0, 100.0], cv=3, scoring='neg_log_loss', max_iter=3000,
                                                       random_state=s).fit(Xd, lab)
                        def w(Z):
                            pp = np.clip(clf.predict_proba(Z)[:, 1], 1e-12, 1 - 1e-12)
                            return np.clip(pp / (1 - pp) * (len(Xf) / len(hf)), 1e-3, 1e3)
                        wc, wt = w(Xf), w(Xe[he])
                        o = X.conformal_eval(lpc, yc, lpt[he], yt[he], alpha, wc, wt)
                        for kk in agg:
                            agg[kk] += o[kk] * len(he) / len(te)
                        Xev = np.vstack([Xf, Xe[he]]); lev = np.r_[np.zeros(len(Xf)), np.ones(len(he))]
                        diag.append(dict(acc=float((clf.predict(Xev) == lev).mean()), ess=X.ess(wc) / len(wc),
                                         sat_t=float((wt >= 999.9).mean()), sat_c=float((wc <= 1.0001e-3).mean())))
                    for kk in ('acc', 'ess', 'sat_t', 'sat_c'):
                        agg[kk] = float(np.mean([d_[kk] for d_ in diag]))
                    res[f'wcp|{dirn}|{m}|{sp}|{s}'] = agg
        print(dirn, s, {sp: (round(res[f'wcp|{dirn}|saga|{sp}|{s}']['coverage'], 3), round(res[f'wcp|{dirn}|saga|{sp}|{s}']['full'], 3),
                             round(res[f'wcp|{dirn}|saga|{sp}|{s}']['ess'], 3)) for sp in SPACES if f'wcp|{dirn}|saga|{sp}|{s}' in res}, flush=True)
json.dump(res, open(OUT, 'w'), indent=0)
