"""Cross-platform (aerial <-> ground) multimodal perception: models, training, calibration, conformal
prediction and metrics. All models operate on frozen foundation-model features:
  a : CLIP ViT-B/32 embedding of the RGB crop (appearance modality)
  d : CLIP ViT-B/32 embedding of the monocular-depth crop (geometric modality, learned part)
  g : 10-d viewpoint-normalised geometric descriptor (geometric modality, explicit part)
"""
import math, json
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(int(__import__('os').environ.get('XP_THREADS', '1')))
CACHE = '/home/claude/work/cache'
CLASSES = ['person', 'car', 'van', 'truck', 'two-wheeler']
C = len(CLASSES)
DEV = 'cpu'


# =============================================================================================== data
def l2n(x):
    x = np.asarray(x, np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


class Bank:
    """Feature bank for the benchmark objects."""
    def __init__(self):
        df = pd.read_csv(f'{CACHE}/objects.csv')
        z = np.load(f'{CACHE}/feats_base.npz')
        order = np.argsort(z['obj_id'])
        assert np.all(z['obj_id'][order] == np.arange(len(df)))
        self.df = df
        self.a = l2n(z['f_rgb'][order]); self.d = l2n(z['f_dep'][order]); self.g_raw = z['geo'][order].astype(np.float32)
        self.y = df['label'].values.astype(np.int64)
        self.text = l2n(np.load(f'{CACHE}/text_anchors.npz')['anchors'])
        self.geo_stats = {}
        for dom in df.domain.unique():
            ref = (df.domain == dom) & (df.split == ('train' if dom in ('aerial', 'ground') else 'test'))
            mu = self.g_raw[ref.values].mean(0); sd = self.g_raw[ref.values].std(0) + 1e-6
            self.geo_stats[dom] = (mu, sd)
        self.g = np.zeros_like(self.g_raw)
        for dom, (mu, sd) in self.geo_stats.items():
            m = (df.domain == dom).values
            self.g[m] = np.clip((self.g_raw[m] - mu) / sd, -5, 5)
        self.nat = {d: json.load(open(f'{CACHE}/natural_freq_{d}.json')) for d in ('aerial', 'ground')}

    def idx(self, dom, split):
        return np.where(((self.df.domain == dom) & (self.df.split == split)).values)[0]

    def norm_geo(self, g_raw, dom):
        mu, sd = self.geo_stats[dom]
        return np.clip((g_raw - mu) / sd, -5, 5).astype(np.float32)

    def natural_pool(self, dom, seed):
        """Unlabelled adaptation pool with the platform's natural class frequencies (labels used only to
        subsample, never seen by the learner)."""
        idx = self.idx(dom, 'train'); y = self.y[idx]
        freq = np.array([self.nat[dom].get(c, 0.0) for c in CLASSES])
        cnt = np.array([(y == k).sum() for k in range(C)])
        k_major = int(np.argmax(freq))
        total = cnt[k_major] / freq[k_major]
        rs = np.random.RandomState(1000 + seed)
        keep = []
        for k in range(C):
            ik = idx[y == k]; n = int(min(len(ik), round(total * freq[k])))
            keep.append(rs.choice(ik, n, replace=False))
        return np.concatenate(keep)


def tensors(bank, idx, a=None, d=None, g=None):
    a = bank.a[idx] if a is None else a
    d = bank.d[idx] if d is None else d
    g = bank.g[idx] if g is None else g
    return torch.from_numpy(a), torch.from_numpy(d), torch.from_numpy(g)


# =============================================================================================== models
class MLP(nn.Module):
    def __init__(self, i, h, o, p=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, o))
    def forward(self, x):
        return self.net(x)


class EarlyFusion(nn.Module):
    """Concatenation baseline: [a, d, g] -> MLP embedding -> linear classifier."""
    def __init__(self, use=('a', 'd', 'g'), h=256):
        super().__init__()
        self.use = use
        dim = (512 if 'a' in use else 0) + (512 if 'd' in use else 0) + (10 if 'g' in use else 0)
        self.enc = MLP(dim, 512, h); self.ln = nn.LayerNorm(h); self.cls = nn.Linear(h, C)
    def embed(self, a, d, g):
        x = torch.cat([t for k, t in zip(('a', 'd', 'g'), (a, d, g)) if k in self.use], 1)
        return self.ln(self.enc(x))
    def forward(self, a, d, g):
        z = self.embed(a, d, g)
        return self.cls(F.gelu(z)), z


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class XPlat(nn.Module):
    """Proposed cross-platform multimodal network.
    Appearance branch: residual adapter on CLIP image features, classified against frozen language anchors.
    Geometry branch : adapter on [depth-CLIP, geometric descriptor] with learnable cosine prototypes.
    Both branches expose embeddings for cross-platform alignment and post-hoc shift-aware gating."""
    def __init__(self, text, alpha=0.2, scale=30.0, h=256):
        super().__init__()
        self.register_buffer('T', torch.from_numpy(text))
        self.adA = MLP(512, h, 512); self.alpha = alpha; self.s = scale
        self.adG = MLP(522, 512, h); self.lnG = nn.LayerNorm(h)
        self.protoG = nn.Parameter(torch.randn(C, h) * 0.05)
        self.sG = nn.Parameter(torch.tensor(math.log(scale)))
        self.mix = nn.Parameter(torch.zeros(2))  # static (learned) modality prior logits
    def zA(self, a):
        return F.normalize(a + self.alpha * self.adA(a), dim=1)
    def zG(self, d, g):
        return F.normalize(self.lnG(self.adG(torch.cat([d, g], 1))), dim=1)
    def logits(self, a, d, g):
        zA, zG = self.zA(a), self.zG(d, g)
        lA = self.s * zA @ self.T.t()
        lG = self.sG.exp() * zG @ F.normalize(self.protoG, dim=1).t()
        return lA, lG, zA, zG
    def fuse(self, lA, lG, w=None):
        """Log-linear (product-of-experts) pooling of per-modality log-probabilities."""
        if w is None:
            w = torch.softmax(self.mix, 0).expand(lA.shape[0], 2)
        return w[:, :1] * F.log_softmax(lA, 1) + w[:, 1:] * F.log_softmax(lG, 1)
    def forward(self, a, d, g):
        lA, lG, zA, zG = self.logits(a, d, g)
        return self.fuse(lA, lG), (lA, lG, zA, zG)


# =============================================================================================== losses
def coral(xs, xt):
    if xs.shape[0] < 4 or xt.shape[0] < 4:
        return xs.new_zeros(())
    cs = torch.cov(xs.t()); ct = torch.cov(xt.t())
    return ((cs - ct) ** 2).sum() / (4 * xs.shape[1] ** 2) + ((xs.mean(0) - xt.mean(0)) ** 2).sum()


def strat_coral(zs, zt, bs, bt, nb=3):
    """Geometry-conditioned alignment: CORAL computed within strata of viewpoint-normalised relative scale."""
    loss = zs.new_zeros(()); n = 0
    for k in range(nb):
        ms, mt = bs == k, bt == k
        if ms.sum() >= 8 and mt.sum() >= 8:
            loss = loss + coral(zs[ms], zt[mt]); n += 1
    return loss / max(n, 1)


def scale_bins(g, edges):
    """Tertile bins on the depth-normalised relative-scale descriptor (index 7)."""
    return torch.bucketize(g[:, 7].contiguous(), edges)


def proto_contrast(z, y, protos, tau=0.1):
    """Cross-platform prototype contrast: pull (pseudo-)labelled embeddings to the matching class prototype."""
    return F.cross_entropy(z @ F.normalize(protos, dim=1).t() / tau, y)


def info_max(logp):
    p = logp.exp()
    ent = -(p * logp).sum(1).mean()
    pm = p.mean(0)
    div = (pm * torch.log(pm + 1e-8)).sum()
    return ent + div


# =============================================================================================== training
def batches(n, bs, rs):
    p = rs.permutation(n)
    return [p[i:i + bs] for i in range(0, n, bs)]


def train_baseline(method, bank, src, tgt, seed, epochs=30, bs=256, lr=1e-3, wd=1e-4, use=('a', 'd', 'g')):
    """method in {'src', 'dann', 'coral', 'pseudo', 'im', 'oracle'} on the early-fusion network."""
    torch.manual_seed(seed); rs = np.random.RandomState(seed)
    net = EarlyFusion(use=use)
    disc = MLP(256, 256, 1) if method == 'dann' else None
    params = list(net.parameters()) + (list(disc.parameters()) if disc else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    As, Ds, Gs = tensors(bank, src); Ys = torch.from_numpy(bank.y[src])
    At, Dt, Gt = tensors(bank, tgt)
    steps = epochs * math.ceil(len(src) / bs); it = 0
    for ep in range(epochs):
        net.train()
        for bi in batches(len(src), bs, rs):
            ti = rs.randint(0, len(tgt), len(bi))
            out, zs = net(As[bi], Ds[bi], Gs[bi])
            loss = F.cross_entropy(out, Ys[bi])
            if method in ('dann', 'coral', 'pseudo', 'im'):
                ot, zt = net(At[ti], Dt[ti], Gt[ti])
                ramp = min(1.0, it / (0.3 * steps))
                if method == 'dann':
                    lam = 2.0 / (1 + math.exp(-10 * it / steps)) - 1
                    dz = torch.cat([GRL.apply(zs, lam), GRL.apply(zt, lam)])
                    lbl = torch.cat([torch.zeros(len(zs)), torch.ones(len(zt))])
                    loss = loss + F.binary_cross_entropy_with_logits(disc(dz).squeeze(1), lbl)
                elif method == 'coral':
                    loss = loss + 1.0 * coral(zs, zt)
                elif method == 'pseudo':
                    p = F.softmax(ot.detach(), 1); conf, yh = p.max(1); m = conf > 0.9
                    if m.any():
                        loss = loss + ramp * F.cross_entropy(ot[m], yh[m])
                elif method == 'im':
                    loss = loss + 0.3 * ramp * info_max(F.log_softmax(ot, 1))
            opt.zero_grad(); loss.backward(); opt.step(); it += 1
    net.eval()
    return net


def fit_logreg(X, y, seed, C_reg=1.0):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=C_reg, max_iter=2000, random_state=seed)
    m.fit(X, y)
    return m


class XPlatConfig(dict):
    DEFAULT = dict(epochs=30, bs=256, lr=1e-3, wd=1e-4, lam_align=1.0, lam_con=0.5, lam_im=0.0,
                   pl_thresh=0.8, strat=True, align=True, contrast=True, language=True, use_geo=True,
                   use_app=True, depth_norm=True, tau=0.1)
    def __init__(self, **kw):
        super().__init__(self.DEFAULT); self.update(kw)


def train_xplat(bank, src, tgt, seed, cfg=None):
    cfg = cfg or XPlatConfig()
    torch.manual_seed(seed); rs = np.random.RandomState(seed)
    text = bank.text if cfg['language'] else l2n(np.random.RandomState(seed).randn(C, 512))
    net = XPlat(text)
    if not cfg['language']:
        net.T.requires_grad_(False)
        net.Tlearn = nn.Parameter(torch.from_numpy(text.copy()))
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=cfg['lr'], weight_decay=cfg['wd'])
    As, Ds, Gs = tensors(bank, src); Ys = torch.from_numpy(bank.y[src])
    At, Dt, Gt = tensors(bank, tgt)
    if not cfg['depth_norm']:
        Gs = Gs.clone(); Gt = Gt.clone(); Gs[:, 7] = Gs[:, 6]; Gt[:, 7] = Gt[:, 6]
    es = torch.quantile(Gs[:, 7], torch.tensor([1 / 3, 2 / 3])); et = torch.quantile(Gt[:, 7], torch.tensor([1 / 3, 2 / 3]))
    steps = cfg['epochs'] * math.ceil(len(src) / cfg['bs']); it = 0
    protoA = torch.zeros(C, 512); protoGm = torch.zeros(C, 256); init = False
    for ep in range(cfg['epochs']):
        net.train()
        for bi in batches(len(src), cfg['bs'], rs):
            ti = rs.randint(0, len(tgt), len(bi))
            if not cfg['language']:
                net.T = F.normalize(net.Tlearn, dim=1)
            lA, lG, zA, zG = net.logits(As[bi], Ds[bi], Gs[bi])
            y = Ys[bi]
            if not cfg['use_geo']:
                lG = lG * 0; fused = F.log_softmax(lA, 1)
            elif not cfg['use_app']:
                lA = lA * 0; fused = F.log_softmax(lG, 1)
            else:
                fused = net.fuse(lA, lG)
            loss = F.nll_loss(fused, y)
            if cfg['use_app']:
                loss = loss + 0.5 * F.cross_entropy(lA, y)
            if cfg['use_geo']:
                loss = loss + 0.5 * F.cross_entropy(lG, y)
            # source class prototypes (EMA) in each embedding space
            with torch.no_grad():
                for k in range(C):
                    mk = y == k
                    if mk.any():
                        if not init:
                            protoA[k] = zA[mk].mean(0); protoGm[k] = zG[mk].mean(0)
                        else:
                            protoA[k] = 0.9 * protoA[k] + 0.1 * zA[mk].mean(0)
                            protoGm[k] = 0.9 * protoGm[k] + 0.1 * zG[mk].mean(0)
                init = True
            ramp = min(1.0, it / (0.3 * steps))
            if cfg['align'] or cfg['contrast'] or cfg['lam_im'] > 0:
                tA, tG, tzA, tzG = net.logits(At[ti], Dt[ti], Gt[ti])
                if not cfg['use_geo']:
                    tfused = F.log_softmax(tA, 1)
                elif not cfg['use_app']:
                    tfused = F.log_softmax(tG, 1)
                else:
                    tfused = net.fuse(tA, tG)
                if cfg['align']:
                    if cfg['strat']:
                        bsrc = scale_bins(Gs[bi], es); btgt = scale_bins(Gt[ti], et)
                        la = (strat_coral(zA, tzA, bsrc, btgt) if cfg['use_app'] else 0) + \
                             (strat_coral(zG, tzG, bsrc, btgt) if cfg['use_geo'] else 0)
                    else:
                        la = (coral(zA, tzA) if cfg['use_app'] else 0) + (coral(zG, tzG) if cfg['use_geo'] else 0)
                    loss = loss + cfg['lam_align'] * ramp * la
                if cfg['contrast']:
                    with torch.no_grad():
                        conf, yh = tfused.exp().max(1); m = conf > cfg['pl_thresh']
                    if m.sum() > 2:
                        lc = 0
                        if cfg['use_app']:
                            lc = lc + proto_contrast(tzA[m], yh[m], protoA, cfg['tau'])
                        if cfg['use_geo']:
                            lc = lc + proto_contrast(tzG[m], yh[m], protoGm, cfg['tau'])
                        loss = loss + cfg['lam_con'] * ramp * lc
                if cfg['lam_im'] > 0:
                    loss = loss + cfg['lam_im'] * ramp * info_max(tfused)
            opt.zero_grad(); loss.backward(); opt.step(); it += 1
    net.eval()
    net.cfg = cfg
    return net


# =============================================================================================== gating
class ShiftGate:
    """Post-hoc shift estimator. For each modality m, class-conditional Gaussians with a shared (shrunk)
    covariance are fitted on source embeddings; the shift score of a sample is the log-ratio of its minimum
    Mahalanobis distance to the median distance of source calibration samples,
        s_m(x) = log( D_m(x) / median_cal D_m ),
    and modality weights are w_m(x) = softmax_m( b_m - beta * s_m(x) ), with b_m = log(source-calibration accuracy
    of modality m). For beta = 1 this is w_m(x) proportional to acc_m * median_cal D_m / D_m(x)."""
    def __init__(self, beta=1.0, shrink=0.1):
        self.beta, self.shrink = beta, shrink
    def _fit(self, Z, y):
        mus = np.stack([Z[y == k].mean(0) for k in range(C)])
        R = Z - mus[y]
        S0 = np.cov(R.T)
        S = S0 * (1 - self.shrink) + self.shrink * np.eye(Z.shape[1]) * np.trace(S0) / Z.shape[1]
        return mus, np.linalg.inv(S)
    @staticmethod
    def _dist(Z, mus, P):
        d = [(((Z - mu) @ P) * (Z - mu)).sum(1) for mu in mus]
        return np.sqrt(np.maximum(np.min(np.stack(d, 1), 1), 1e-12))
    def fit(self, zA_tr, zG_tr, y_tr, zA_cal, zG_cal, acc_prior=(0.5, 0.5)):
        self.pA = self._fit(zA_tr, y_tr); self.pG = self._fit(zG_tr, y_tr)
        self.ref = [np.median(self._dist(zA_cal, *self.pA)), np.median(self._dist(zG_cal, *self.pG))]
        self.b = np.log(np.asarray(acc_prior, float) + 1e-6)
        return self
    def scores(self, zA, zG):
        return np.log(self._dist(zA, *self.pA) / self.ref[0]), np.log(self._dist(zG, *self.pG) / self.ref[1])
    def weights(self, zA, zG, beta=None):
        beta = self.beta if beta is None else beta
        sA, sG = self.scores(zA, zG)
        lg = np.stack([self.b[0] - beta * sA, self.b[1] - beta * sG], 1)
        lg = lg - lg.max(1, keepdims=True)
        w = np.exp(lg); return w / w.sum(1, keepdims=True), sA, sG


# =============================================================================================== inference helpers
@torch.no_grad()
def xplat_outputs(net, a, d, g):
    lA, lG, zA, zG = net.logits(torch.from_numpy(a), torch.from_numpy(d), torch.from_numpy(g))
    return lA.numpy(), lG.numpy(), zA.numpy(), zG.numpy()


def log_softmax_np(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def fuse_np(lA, lG, w):
    return w[:, :1] * log_softmax_np(lA) + w[:, 1:] * log_softmax_np(lG)


def fit_temperature(logits, y):
    """Temperature scaling on calibration logits (grid + golden refinement on NLL)."""
    def nll(T):
        lp = log_softmax_np(logits / T); return -lp[np.arange(len(y)), y].mean()
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 120))
    T = grid[np.argmin([nll(t) for t in grid])]
    lo, hi = T / 1.2, T * 1.2
    for _ in range(40):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if nll(m1) < nll(m2): hi = m2
        else: lo = m1
    return 0.5 * (lo + hi)


# =============================================================================================== metrics
def metrics(logp, y):
    from sklearn.metrics import f1_score, balanced_accuracy_score
    p = np.exp(logp); pred = p.argmax(1)
    acc = float((pred == y).mean())
    f1 = float(f1_score(y, pred, average='macro', labels=list(range(C)), zero_division=0))
    bacc = float(balanced_accuracy_score(y, pred))
    nll = float(-logp[np.arange(len(y)), np.clip(y, 0, C - 1)].mean())
    onehot = np.eye(C)[y]
    brier = float(((p - onehot) ** 2).sum(1).mean())
    conf = p.max(1); correct = (pred == y).astype(float)
    bins = np.linspace(0, 1, 16); ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    # area under the risk-coverage curve (selective prediction)
    o = np.argsort(-conf); err = 1 - correct[o]
    aurc = float(np.mean(np.cumsum(err) / np.arange(1, len(err) + 1)))
    per_f1 = f1_score(y, pred, average=None, labels=list(range(C)), zero_division=0)
    return dict(acc=acc, f1=f1, bacc=bacc, nll=nll, brier=brier, ece=float(ece), aurc=aurc,
                per_f1=[float(v) for v in per_f1])


def macro_f1_subset(logp, y, labels):
    from sklearn.metrics import f1_score
    pred = logp.argmax(1)
    return float(f1_score(y, pred, average='macro', labels=labels, zero_division=0))


# =============================================================================================== conformal
def lac_scores(logp, y):
    return 1.0 - np.exp(logp[np.arange(len(y)), y])


def weighted_quantile_threshold(cal_scores, w_cal, w_test, alpha):
    """Tibshirani et al. (2019) weighted split-conformal threshold for each test point.
    Returns per-test thresholds (np.inf when the (1-alpha) mass is not reached by finite scores)."""
    o = np.argsort(cal_scores); s = cal_scores[o]; wc = w_cal[o]
    cw = np.cumsum(wc)
    out = np.empty(len(w_test))
    for i, wt in enumerate(w_test):
        tot = cw[-1] + wt
        target = (1 - alpha) * tot
        k = np.searchsorted(cw, target, side='left')
        out[i] = s[k] if k < len(s) else np.inf
    return out


def domain_ratio(Xs, Xt_fit, X_evals, seed, clip=(1e-3, 1e3)):
    """Density ratios w(x) = p_T(x)/p_S(x) from one probabilistic domain classifier, evaluated on each array in X_evals."""
    from sklearn.linear_model import LogisticRegression
    X = np.vstack([Xs, Xt_fit]); lab = np.r_[np.zeros(len(Xs)), np.ones(len(Xt_fit))]
    clf = LogisticRegression(C=0.1, max_iter=3000, random_state=seed).fit(X, lab)
    out = []
    for Xe in X_evals:
        p = np.clip(clf.predict_proba(Xe)[:, 1], 1e-6, 1 - 1e-6)
        out.append(np.clip(p / (1 - p) * (len(Xs) / len(Xt_fit)), *clip))
    return out


def ess(w):
    return float(w.sum() ** 2 / (w ** 2).sum())


def conformal_eval(logp_cal, y_cal, logp_test, y_test, alpha=0.1, w_cal=None, w_test=None):
    sc = lac_scores(logp_cal, y_cal)
    if w_cal is None:
        n = len(sc); q = np.sort(sc)[min(n - 1, int(math.ceil((n + 1) * (1 - alpha))) - 1)]
        thr = np.full(len(y_test), q)
    else:
        thr = weighted_quantile_threshold(sc, w_cal, w_test, alpha)
    sets = (1.0 - np.exp(logp_test)) <= thr[:, None]
    cover = sets[np.arange(len(y_test)), y_test]
    size = sets.sum(1)
    return dict(coverage=float(cover.mean()), size=float(size.mean()), singleton=float((size == 1).mean()),
                full=float((size == C).mean()), empty=float((size == 0).mean()),
                class_cov=[float(cover[y_test == k].mean()) if (y_test == k).any() else float('nan') for k in range(C)])


# =============================================================================================== detection
VD_MAP = {1: 0, 2: 0, 4: 1, 5: 2, 6: 3, 3: 4, 10: 4}
KT_MAP = {0: 1, 1: 2, 2: 3, 3: 0, 4: 0, 5: 4}
COCO2H = {0: 0, 2: 1, 7: 3, 1: 4, 3: 4}   # person, car, truck, bicycle/motorcycle -> harmonised ids (bus dropped)


def load_gt(img_path):
    """Return (boxes[x,y,w,h], cls) for evaluated objects and ignore boxes for one benchmark image."""
    import os
    boxes, cls, ign = [], [], []
    if 'VisDrone' in img_path:
        ann = img_path.replace('/images/', '/annotations/').rsplit('.', 1)[0] + '.txt'
        for line in open(ann):
            p = line.strip().split(',')
            if len(p) < 8:
                continue
            x, y, w, h, sc, c = map(int, p[:6])
            if c == 0 or sc == 0:
                ign.append([x, y, w, h]); continue
            if c in VD_MAP and min(w, h) >= 10:
                boxes.append([x, y, w, h]); cls.append(VD_MAP[c])
            else:
                ign.append([x, y, w, h])
    else:
        lab = img_path.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
        from PIL import Image
        with Image.open(img_path) as im:
            W, H = im.size
        for line in open(lab):
            p = line.split()
            c = int(p[0]); cx, cy, w, h = [float(v) for v in p[1:5]]
            w, h = w * W, h * H; x, y = cx * W - w / 2, cy * H - h / 2
            if c in KT_MAP and min(w, h) >= 10:
                boxes.append([x, y, w, h]); cls.append(KT_MAP[c])
            else:
                ign.append([x, y, w, h])
    return np.array(boxes, np.float32).reshape(-1, 4), np.array(cls, np.int64), np.array(ign, np.float32).reshape(-1, 4)


def iou_xywh(a, B):
    if len(B) == 0:
        return np.zeros(0)
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = B[:, 0], B[:, 1], B[:, 0] + B[:, 2], B[:, 1] + B[:, 3]
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    return inter / (a[2] * a[3] + B[:, 2] * B[:, 3] - inter + 1e-9)


def ioa_xywh(a, B):
    """Intersection over the detection's own area (for ignore regions)."""
    if len(B) == 0:
        return np.zeros(0)
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = B[:, 0], B[:, 1], B[:, 0] + B[:, 2], B[:, 1] + B[:, 3]
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    return iw * ih / (a[2] * a[3] + 1e-9)


def average_precision(dets, gts, cls_id, thr):
    """dets: list of (img, score, box); gts: dict img -> (boxes, cls, ign). VOC all-point AP."""
    npos = sum(int((g[1] == cls_id).sum()) for g in gts.values())
    if npos == 0:
        return float('nan')
    used = {k: np.zeros(int((g[1] == cls_id).sum()), bool) for k, g in gts.items()}
    tp, fp = [], []
    for img, sc, box in sorted(dets, key=lambda t: -t[1]):
        gb, gc, ig = gts[img]
        G = gb[gc == cls_id]
        ious = iou_xywh(box, G)
        j = int(np.argmax(ious)) if len(ious) else -1
        if j >= 0 and ious[j] >= thr and not used[img][j]:
            used[img][j] = True; tp.append(1); fp.append(0); continue
        # detections on ignore regions or on objects of other ignored categories do not count as false positives
        if len(ig) and np.max(ioa_xywh(box, ig)) >= 0.5:
            continue
        if j >= 0 and ious[j] >= thr and used[img][j]:
            tp.append(0); fp.append(1); continue
        tp.append(0); fp.append(1)
    if not tp:
        return 0.0
    tp = np.cumsum(tp); fp = np.cumsum(fp)
    rec = tp / npos; prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.r_[0, rec, 1]; mpre = np.r_[0, prec, 0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def det_metrics(props, probs, imgs, gts, classes=range(C)):
    """props rows: [img_idx, x, y, w, h, conf, coco_cls]; probs: (N, C) class probabilities or None for COCO mapping."""
    out = {}
    for thr in (0.5, 0.75):
        aps = []
        for c in classes:
            dets = []
            for r, row in enumerate(props):
                im = imgs[int(row[0])]
                if probs is None:
                    hc = COCO2H.get(int(row[6]), -1)
                    if hc == c:
                        dets.append((im, float(row[5]), row[1:5]))
                else:
                    dets.append((im, float(row[5]) * float(probs[r, c]), row[1:5]))
            aps.append(average_precision(dets, gts, c, thr))
        out[f'AP{int(thr * 100)}'] = aps
    return out


def proposal_recall(props, imgs, gts, thr=0.5):
    hit, tot = 0, 0
    by = {}
    for row in props:
        by.setdefault(imgs[int(row[0])], []).append(row[1:5])
    for im, (gb, gc, ig) in gts.items():
        P = np.array(by.get(im, []), np.float32).reshape(-1, 4)
        for b in gb:
            tot += 1
            if len(P) and np.max(iou_xywh(b, P)) >= thr:
                hit += 1
    return hit / max(tot, 1)
