"""Revision library: confirmation data, configurable baselines (for fair tuning), recent label-free transfer methods
on the same frozen features (TransCLIP, TDA, mean-teacher self-training with adversarial alignment, cross-view
contrastive VLM adapter), SAGA variants (descriptor ablations, complementarity-aware admission, negative control),
and helpers for cluster-level resampling.

Nothing in this file changes the behaviour of the code used for the submitted results (xplat.py, saga.py, runlib.py);
SAGA2 with its default arguments reproduces saga.SAGA exactly."""
import math, os, sys
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '/home/claude/work/scripts')
import xplat as X
import experts as EX
import runlib as R
import bench_io as B
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

C = X.C
GEO_NAMES = ['log_aspect', 'depth_in', 'depth_contrast', 'depth_iqr', 'depth_grad', 'depth_grad_y',
             'rel_scale', 'rel_scale_depth', 'y_pos', 'abs_scale']
G2D = [0, 6, 8, 9]                      # 2D box geometry only: aspect, image-relative scale, vertical position, area
GDEPTH = [1, 2, 3, 4, 5, 7]             # depth-derived descriptor entries (sigma = index 7)
NOSIGMA = [0, 1, 2, 3, 4, 5, 6, 8, 9]


# ======================================================================================= confirmation data
class Confirm:
    """Frozen features of the confirmation benchmark (scripts/prep_confirm.py, scripts/extract_confirm.py)."""
    PLATFORM = {'aerial_conf': 'aerial', 'ground_conf': 'ground', 'voc_conf': None}

    def __init__(self, bank):
        df = pd.read_csv(f'{X.CACHE}/confirm_objects.csv')
        z = np.load(f'{X.CACHE}/feats_confirm.npz')
        order = np.argsort(z['obj_id']); assert np.all(z['obj_id'][order] == np.arange(len(df)))
        a = X.l2n(z['f_rgb'][order]); d = X.l2n(z['f_dep'][order]); g_raw = z['geo'][order].astype(np.float32)
        self.sets = {}
        for dom in df.domain.unique():
            m = (df.domain == dom).values
            plat = self.PLATFORM[dom]
            if plat is not None:   # statistics of the platform's own unlabelled training pool (deployment setting)
                g = bank.norm_geo(g_raw[m], plat)
            else:                  # hand-held photographs: own statistics, as for the original VOC external set
                mu = g_raw[m].mean(0); sd = g_raw[m].std(0) + 1e-6
                g = np.clip((g_raw[m] - mu) / sd, -5, 5).astype(np.float32)
            sub = df[m].reset_index(drop=True)
            self.sets[dom] = dict(a=a[m], d=d[m], g=g, y=sub['label'].values.astype(np.int64), df=sub,
                                  img=sub['img'].values, group=sub['group'].values,
                                  labels=sorted(set(sub['label'].tolist())))


CONF_OF = {'ground>aerial': ['aerial_conf'], 'aerial>ground': ['ground_conf', 'voc_conf']}


# ======================================================================================= configurable early-fusion baselines
def train_baseline2(method, bank, src, tgt, seed, epochs=30, bs=256, lr=1e-3, wd=1e-4, adv_w=1.0, coral_w=1.0,
                    pl_thr=0.9, pl_w=1.0, im_w=0.3, use=('a', 'd', 'g')):
    """xplat.train_baseline with exposed hyper-parameters; with the defaults it consumes the random streams exactly
    like the original and returns the same network."""
    torch.manual_seed(seed); rs = np.random.RandomState(seed)
    net = X.EarlyFusion(use=use)
    disc = X.MLP(256, 256, 1) if method == 'dann' else None
    params = list(net.parameters()) + (list(disc.parameters()) if disc else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    As, Ds, Gs = X.tensors(bank, src); Ys = torch.from_numpy(bank.y[src])
    At, Dt, Gt = X.tensors(bank, tgt)
    steps = epochs * math.ceil(len(src) / bs); it = 0
    for ep in range(epochs):
        net.train()
        for bi in X.batches(len(src), bs, rs):
            ti = rs.randint(0, len(tgt), len(bi))
            out, zs = net(As[bi], Ds[bi], Gs[bi])
            loss = F.cross_entropy(out, Ys[bi])
            if method in ('dann', 'coral', 'pseudo', 'im'):
                ot, zt = net(At[ti], Dt[ti], Gt[ti])
                ramp = min(1.0, it / (0.3 * steps))
                if method == 'dann':
                    lam = 2.0 / (1 + math.exp(-10 * it / steps)) - 1
                    dz = torch.cat([X.GRL.apply(zs, lam), X.GRL.apply(zt, lam)])
                    lbl = torch.cat([torch.zeros(len(zs)), torch.ones(len(zt))])
                    loss = loss + adv_w * F.binary_cross_entropy_with_logits(disc(dz).squeeze(1), lbl)
                elif method == 'coral':
                    loss = loss + coral_w * X.coral(zs, zt)
                elif method == 'pseudo':
                    p = F.softmax(ot.detach(), 1); conf, yh = p.max(1); m = conf > pl_thr
                    if m.any():
                        loss = loss + pl_w * ramp * F.cross_entropy(ot[m], yh[m])
                elif method == 'im':
                    loss = loss + im_w * ramp * X.info_max(F.log_softmax(ot, 1))
            opt.zero_grad(); loss.backward(); opt.step(); it += 1
    net.eval()
    return net


def train_mean_teacher(bank, src, tgt, seed, epochs=30, bs=256, lr=1e-3, wd=1e-4, thr=0.8, adv_w=0.1, ema=0.99,
                       drop=0.2, noise=0.02):
    """Mean-teacher self-training with adversarial feature alignment on the early-fusion network: the principle of
    adaptive-teacher detectors used for cross-domain UAV detection, transferred to frozen object features. The EMA
    teacher labels weakly perturbed target objects (confidence > thr), the student learns them from strongly perturbed
    inputs (feature dropout and Gaussian noise) while a domain discriminator aligns source and target embeddings."""
    torch.manual_seed(seed); rs = np.random.RandomState(seed)
    stu = X.EarlyFusion(); tea = X.EarlyFusion(); tea.load_state_dict(stu.state_dict())
    for p in tea.parameters():
        p.requires_grad_(False)
    disc = X.MLP(256, 256, 1)
    opt = torch.optim.AdamW(list(stu.parameters()) + list(disc.parameters()), lr=lr, weight_decay=wd)
    As, Ds, Gs = X.tensors(bank, src); Ys = torch.from_numpy(bank.y[src])
    At, Dt, Gt = X.tensors(bank, tgt)
    steps = epochs * math.ceil(len(src) / bs); it = 0

    def strong(a, d, g):
        def pert(x):
            m = (torch.rand_like(x) > drop).float() / (1 - drop)
            return x * m + noise * torch.randn_like(x)
        return pert(a), pert(d), g + 5 * noise * torch.randn_like(g)
    for ep in range(epochs):
        stu.train(); tea.eval()
        for bi in X.batches(len(src), bs, rs):
            ti = rs.randint(0, len(tgt), len(bi))
            out, zs = stu(As[bi], Ds[bi], Gs[bi])
            loss = F.cross_entropy(out, Ys[bi])
            ramp = min(1.0, it / (0.3 * steps))
            with torch.no_grad():
                pt = F.softmax(tea(At[ti], Dt[ti], Gt[ti])[0], 1); conf, yh = pt.max(1); m = conf > thr
            ot, zt = stu(*strong(At[ti], Dt[ti], Gt[ti]))
            if m.any():
                loss = loss + ramp * F.cross_entropy(ot[m], yh[m])
            lam = 2.0 / (1 + math.exp(-10 * it / steps)) - 1
            dz = torch.cat([X.GRL.apply(zs, lam), X.GRL.apply(zt, lam)])
            lbl = torch.cat([torch.zeros(len(zs)), torch.ones(len(zt))])
            loss = loss + adv_w * F.binary_cross_entropy_with_logits(disc(dz).squeeze(1), lbl)
            opt.zero_grad(); loss.backward(); opt.step(); it += 1
            with torch.no_grad():
                for pt_, ps_ in zip(tea.parameters(), stu.parameters()):
                    pt_.mul_(ema).add_((1 - ema) * ps_)
                for bt_, bs_ in zip(tea.buffers(), stu.buffers()):
                    bt_.copy_(bs_)
    tea.eval()
    return tea


def train_xview(bank, src, tgt, seed, epochs=30, lam_con=0.5, thr=0.8, lam_txt=0.5, alpha=0.2):
    """Cross-view contrastive VLM adapter: a residual adapter on the CLIP appearance embedding classified against the
    language anchors, trained with source cross-entropy, target image-text alignment on confident pseudo-labels and
    image-image contrast between target embeddings and source class prototypes (object-level analogue of cross-view
    contrastive alignment for open-vocabulary aerial recognition)."""
    torch.manual_seed(seed); rs = np.random.RandomState(seed)
    net = X.XPlat(bank.text, alpha=alpha)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    As, Ys = torch.from_numpy(bank.a[src]), torch.from_numpy(bank.y[src]); At = torch.from_numpy(bank.a[tgt])
    steps = epochs * math.ceil(len(src) / 256); it = 0
    proto = torch.zeros(C, 512); init = False
    for ep in range(epochs):
        net.train()
        for bi in X.batches(len(src), 256, rs):
            ti = rs.randint(0, len(tgt), len(bi))
            zA = net.zA(As[bi]); lA = net.s * zA @ net.T.t(); y = Ys[bi]
            loss = F.cross_entropy(lA, y)
            with torch.no_grad():
                for k in range(C):
                    mk = y == k
                    if mk.any():
                        proto[k] = zA[mk].mean(0) if not init else 0.9 * proto[k] + 0.1 * zA[mk].mean(0)
                init = True
            ramp = min(1.0, it / (0.3 * steps))
            tz = net.zA(At[ti]); tl = net.s * tz @ net.T.t()
            with torch.no_grad():
                conf, yh = F.softmax(tl, 1).max(1); m = conf > thr
            if m.sum() > 2:
                loss = loss + ramp * (lam_txt * F.cross_entropy(tl[m], yh[m]) + lam_con * X.proto_contrast(tz[m], yh[m], proto, 0.1))
            opt.zero_grad(); loss.backward(); opt.step(); it += 1
    net.eval()
    return net


# ======================================================================================= transductive / test-time methods
def transclip(feats, text, y_init=None, lam=1.0, n_neighbors=3, max_iter=10, inner=5):
    """TransCLIP (Zanella et al., NeurIPS 2024), zero-shot setting, CPU port of the reference implementation:
    Gaussian-mixture likelihood with a shared diagonal covariance, kNN Laplacian term and KL penalty towards the
    initial (language) predictions. Returns class probabilities for the batch."""
    q = torch.from_numpy(np.asarray(feats, np.float32)); N, d = q.shape
    T = torch.from_numpy(np.asarray(text, np.float32))
    if y_init is None:
        y_hat = F.softmax(100.0 * q @ T.t(), 1)
    else:
        y_hat = torch.from_numpy(np.asarray(y_init, np.float32))
    z = y_hat.clone()
    # mu init: 8 most confident objects per class
    mu = torch.zeros(C, d)
    topv, topi = torch.topk(z, k=min(8, N), dim=0)
    for c in range(C):
        mu[c] = (q[topi[:, c]] * topv[:, c:c + 1]).mean(0)
    mu = mu / mu.norm(dim=-1, keepdim=True)
    std = torch.ones(d) / d
    aff = q @ q.t()
    knn = aff.topk(n_neighbors + 1, -1).indices[:, 1:]
    rows = torch.arange(N).unsqueeze(1).repeat(1, n_neighbors).flatten(); cols = knn.flatten()
    W = torch.sparse_coo_tensor(torch.stack([rows, cols]), aff[rows, cols], size=(N, N))
    for k in range(max_iter + 1):
        ll = -0.5 * (((q[:, None, :] - mu[None]) ** 2) / std[None, None]).sum(-1)
        for _ in range(inner):
            inter = ll + (50 / (n_neighbors * 2)) * (torch.sparse.mm(W.t(), z) + torch.sparse.mm(W, z))
            inter = inter - inter.max(1, keepdim=True)[0]
            inter = (y_hat ** lam) * torch.exp(inter / 50)
            z = inter / inter.sum(1, keepdim=True)
        if k == max_iter:
            break
        w = z / N
        mu = (w.t() @ q) / w.sum(0).unsqueeze(-1); mu = mu / mu.norm(dim=-1, keepdim=True)
        std = (w[:, :, None] * (q[:, None, :] - mu[None]) ** 2).sum((0, 1)) / w.sum()
    return z.numpy().astype(np.float64)


def tda(feats, text, order_seed=0, pos=(3, 2.0, 5.0), neg=(2, 0.117, 1.0), neg_enabled=True, ent=(0.2, 0.5), mask=(0.03, 1.0)):
    """TDA (Karmanov et al., CVPR 2024): training-free dynamic adapter with positive and negative caches, processed as
    a stream in a fixed random order. pos/neg = (shot capacity, alpha, beta). Returns logits for the batch."""
    f = np.asarray(feats, np.float64); T = np.asarray(text, np.float64); N = len(f)
    order = np.random.RandomState(order_seed).permutation(N)
    out = np.zeros((N, C)); pcache, ncache = {}, {}
    maxent = math.log2(C)

    def upd(cache, k, item, cap):
        if k in cache:
            if len(cache[k]) < cap:
                cache[k].append(item)
            elif item[1] < cache[k][-1][1]:
                cache[k][-1] = item
            cache[k] = sorted(cache[k], key=lambda t: t[1])
        else:
            cache[k] = [item]

    def cache_logits(x, cache, alpha, beta, neg_mask=None):
        keys, vals = [], []
        for k in sorted(cache):
            for it in cache[k]:
                keys.append(it[0])
                if neg_mask is None:
                    v = np.zeros(C); v[k] = 1; vals.append(v)
                else:
                    vals.append(((it[2] > neg_mask[0]) & (it[2] < neg_mask[1])).astype(float))
        Kk = np.stack(keys); V = np.stack(vals)
        aff = x @ Kk.T
        return alpha * (np.exp(-(beta - beta * aff)) @ V)
    for i in order:
        x = f[i]; lg = 100.0 * x @ T.T
        p = np.exp(lg - lg.max()); p /= p.sum()
        loss = float(-(p * np.log(p + 1e-12)).sum()); pe = loss / maxent; pred = int(lg.argmax())
        upd(pcache, pred, (x, loss), pos[0])
        if neg_enabled and ent[0] < pe < ent[1]:
            upd(ncache, pred, (x, loss, p), neg[0])
        fl = lg.copy()
        if pcache:
            fl = fl + cache_logits(x, pcache, pos[1], pos[2])
        if neg_enabled and ncache:
            fl = fl - cache_logits(x, ncache, neg[1], neg[2], mask)
        out[i] = fl
    return out


class RRunner:
    """Runner for the revision methods; raw(a, d, g) -> (unnormalised log-scores, embedding), like runlib.Runner.
    Transductive and test-time methods adapt on the batch they are applied to."""
    def __init__(self, kind, obj=None, seed=0, **kw):
        self.kind, self.obj, self.seed, self.kw = kind, obj, seed, kw
        self.text = R.bank.text
    def raw(self, a, d, g, beta=None):
        k, o = self.kind, self.obj
        if k == 'wise_w':          # zero-shot + LP-A ensemble with a tuned mixing weight
            w = self.kw['w']
            return w * X.log_softmax_np(100.0 * a @ self.text.T) + (1 - w) * X.log_softmax_np(o.decision_function(a)), a
        if k == 'lp':              # logistic probe on a column set
            x = np.hstack({'a': [a], 'ag': [a, d, g]}[self.kw['cols']]); return o.decision_function(x), x
        if k == 'transclip_zs':
            return np.log(transclip(a, self.text, None, **self.kw) + 1e-12), a
        if k == 'transclip_wise':  # TransCLIP initialised with the zero-shot + LP-A ensemble posterior
            l1 = X.log_softmax_np(100.0 * a @ self.text.T); l2 = X.log_softmax_np(o.decision_function(a))
            p0 = np.exp(X.log_softmax_np(0.5 * l1 + 0.5 * l2))
            return np.log(transclip(a, self.text, p0, **self.kw) + 1e-12), a
        if k == 'tda':
            return tda(a, self.text, order_seed=self.seed, **self.kw), a
        if k == 'early':
            with torch.no_grad():
                out, z = o(torch.from_numpy(a), torch.from_numpy(d), torch.from_numpy(g))
            return out.numpy(), z.numpy()
        if k == 'xplat_app':
            with torch.no_grad():
                lA, lG, zA, zG = o.logits(torch.from_numpy(a), torch.from_numpy(d), torch.from_numpy(g))
            return lA.numpy(), zA.numpy()
        if k == 'saga2':
            return o.mixture(a, d, g, beta), np.hstack([a, d])
        raise ValueError(k)


# ======================================================================================= SAGA variants
def col_inputs(spec, a, d, g):
    """Column specification -> input matrix. Tokens: a, d, g (full descriptor), g2d, gdepth, gnosigma."""
    parts = {'a': a, 'd': d, 'g': g, 'g2d': g[:, G2D], 'gdepth': g[:, GDEPTH], 'gnosigma': g[:, NOSIGMA]}
    return np.hstack([parts[c] for c in spec])


class ColExpert:
    def __init__(self, spec, C_reg=1.0, noise=False):
        self.spec, self.C_reg, self.noise = list(spec), C_reg, noise
    def inputs(self, a, d, g):
        x = col_inputs(self.spec, a, d, g)
        if self.noise:   # negative control: inputs that carry no category information
            h = int(abs(float(np.round(x[:, 0].sum() * 1e4))) % (2 ** 31))
            x = np.random.RandomState(h).normal(size=x.shape).astype(np.float32)
        return x
    def fit(self, a, d, g, y, seed):
        self.clf = LogisticRegression(C=self.C_reg, max_iter=3000, random_state=seed).fit(self.inputs(a, d, g), y)
        return self
    def logits(self, a, d, g):
        return self.clf.decision_function(self.inputs(a, d, g))


def kappa_stats(pred, ref, groups, B=500, seed=0):
    """Cohen's kappa between out-of-fold expert predictions and pseudo-labels, with a one-sided 95% lower bound
    from an image-level bootstrap."""
    def kap(p, r):
        po = float((p == r).mean())
        pe = float(sum((p == k).mean() * (r == k).mean() for k in range(C)))
        return (po - pe) / max(1 - pe, 1e-12), po, pe
    k0, po, pe = kap(pred, ref)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == j)[0] for j in range(len(ug))]
    rs = np.random.RandomState(seed); ks = []
    for _ in range(B):
        pick = rs.randint(0, len(ug), len(ug))
        idx = np.concatenate([members[j] for j in pick])
        ks.append(kap(pred[idx], ref[idx])[0])
    return dict(kappa=k0, agree=po, chance=pe, kappa_lo=float(np.percentile(ks, 5)))


class SAGA2:
    """saga.SAGA with optional extensions (defaults reproduce saga.SAGA exactly):
      target_expert : column specification of the target expert (see col_inputs)
      admission     : 'floor'  -> estimated accuracy (Eq. 5) above the language expert's source accuracy (submitted rule)
                      'kappa'  -> complementarity-aware rule: cross-fitted agreement with the pseudo-labels exceeds
                                  chance (Cohen's kappa lower bound > 0, image-grouped folds and bootstrap)
                      'none'   -> always admitted
      folds         : 'object' (submitted) or 'image' (StratifiedGroupKFold by image) for the agreement estimate
      noise_target  : negative control with uninformative target-expert inputs"""
    def __init__(self, text, beta=1.0, frac=0.5, target_expert=('d', 'g'), admission='floor', use_shift=True,
                 use_language=True, gate='shift', folds='object', noise_target=False):
        self.text, self.beta, self.frac = text, beta, frac
        self.target_cols = list(target_expert) if target_expert else None
        self.admission, self.use_shift, self.use_language, self.gate_mode = admission, use_shift, use_language, gate
        self.folds, self.noise_target = folds, noise_target

    def fit(self, tr, cal, tgt, seed, tgt_groups=None):
        import saga as SG
        a, d, g, y = tr; ac, dc, gc, yc = cal
        self.experts, self.T, self.prior, self.gauss, self.ref, self.kind = [], [], [], [], [], []
        if self.use_language:
            zs = EX.ZeroShot(self.text)
            self._add(zs, X.fit_temperature(zs.logits(ac, dc, gc), yc), float((zs.logits(ac, dc, gc).argmax(1) == yc).mean()),
                      None, None, 'language')
        app = SG.LinearExpert(['a']).fit(a, d, g, y, seed)
        Gs = EX.Gaussians(0.1).fit(app.inputs(a, d, g), y)
        self._add(app, X.fit_temperature(app.logits(ac, dc, gc), yc), float((app.logits(ac, dc, gc).argmax(1) == yc).mean()),
                  Gs, float(np.median(Gs.dist(app.inputs(ac, dc, gc)))), 'source')
        self.floor = self.prior[0]
        self.n_teacher = len(self.experts)
        self.T_teacher = 1.0
        self.T_teacher = X.fit_temperature(self.mixture(ac, dc, gc, upto=self.n_teacher), yc)
        self.admitted, self.acc_hat, self.cv_agree, self.prec_hat, self.n_pseudo = False, np.nan, np.nan, np.nan, 0
        self.kappa = {}
        if self.target_cols is not None and tgt is not None:
            lp_t = self.logp_teacher(*tgt)
            keep, yh, conf = SG.pseudo_select(lp_t, self.frac)
            self.n_pseudo = len(keep); self.prec_hat = float(conf.mean())
            ta, td, tg = (v[keep] for v in tgt)
            ex = ColExpert(self.target_cols, noise=self.noise_target)
            Xp = ex.inputs(ta, td, tg)
            grp = None if tgt_groups is None else np.asarray(tgt_groups)[keep]
            oof = np.full(len(yh), -1); agree = []
            if self.folds == 'image' and grp is not None:
                splits = StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(Xp, yh, grp)
            else:
                splits = StratifiedKFold(5, shuffle=True, random_state=seed).split(Xp, yh)
            for i_a, i_b in splits:
                c = LogisticRegression(C=1.0, max_iter=3000, random_state=seed).fit(Xp[i_a], yh[i_a])
                pb = c.predict(Xp[i_b]); oof[i_b] = pb
                agree.append(float((pb == yh[i_b]).mean()))
            self.cv_agree = float(np.mean(agree))
            self.acc_hat = self.cv_agree * self.prec_hat + (1 - self.cv_agree) * (1 - self.prec_hat) / (C - 1)
            self.kappa = kappa_stats(oof, yh, grp if grp is not None else np.arange(len(yh)), seed=seed)
            self.oof, self.pseudo_y, self.pseudo_idx, self.pseudo_conf = oof, yh, keep, conf
            if self.admission == 'none':
                self.admitted = True
            elif self.admission == 'kappa':
                self.admitted = self.kappa['kappa_lo'] > 0.0
            else:
                self.admitted = self.acc_hat > self.floor
            if self.admitted:
                ex.fit(ta, td, tg, yh, seed)
                Gt = EX.Gaussians(0.1).fit(Xp, yh)
                self._add(ex, X.fit_temperature(ex.logits(ta, td, tg), yh), self.acc_hat, Gt, float(np.median(Gt.dist(Xp))), 'target')
            self.target_expert_obj = ex if self.admitted else None
        self.b = np.log(np.asarray(self.prior) + 1e-6)
        return self

    def _add(self, e, T, prior, G, ref, kind):
        self.experts.append(e); self.T.append(T); self.prior.append(prior); self.gauss.append(G); self.ref.append(ref)
        self.kind.append(kind)

    def shift_scores(self, a, d, g, upto=None):
        n = len(self.experts) if upto is None else upto
        S = []
        for e, G, r in list(zip(self.experts, self.gauss, self.ref))[:n]:
            S.append(np.zeros(len(a)) if G is None else np.log(G.dist(e.inputs(a, d, g)) / r))
        return np.stack(S, 1)

    def weights(self, a, d, g, beta=None, upto=None):
        n = len(self.experts) if upto is None else upto
        beta = self.beta if beta is None else beta
        b = np.log(np.asarray(self.prior[:n]) + 1e-6)
        if self.gate_mode == 'uniform':
            lg = np.zeros((len(a), n))
        elif self.gate_mode == 'entropy':
            ent = []
            for e, T in list(zip(self.experts, self.T))[:n]:
                lp = X.log_softmax_np(e.logits(a, d, g) / T); ent.append(-(np.exp(lp) * lp).sum(1))
            lg = -np.stack(ent, 1)
        elif self.use_shift:
            lg = b[None] - beta * np.maximum(self.shift_scores(a, d, g, n), 0.0)
        else:
            lg = np.repeat(b[None], len(a), 0)
        lg = lg - lg.max(1, keepdims=True); w = np.exp(lg)
        return w / w.sum(1, keepdims=True)

    def mixture(self, a, d, g, beta=None, upto=None):
        n = len(self.experts) if upto is None else upto
        w = self.weights(a, d, g, beta, n); out = 0
        for j, (e, T) in enumerate(list(zip(self.experts, self.T))[:n]):
            out = out + w[:, j:j + 1] * X.log_softmax_np(e.logits(a, d, g) / T)
        return out

    def logp_teacher(self, a, d, g):
        return X.log_softmax_np(self.mixture(a, d, g, upto=self.n_teacher) / self.T_teacher)

    def logp(self, a, d, g, beta=None):
        return X.log_softmax_np(self.mixture(a, d, g, beta))


# ======================================================================================= metrics helpers
def mf1_from_cm(cm, labels=None):
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    den = 2 * tp + fp + fn
    f = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    if labels is not None:
        f = f[labels]
    return float(np.mean(f))


def cm_of(y, p):
    return np.bincount(y * C + p, minlength=C * C).reshape(C, C).astype(float)
