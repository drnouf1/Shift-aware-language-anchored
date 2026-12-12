"""SAGA: shift-aware, geometry-admitting and language-anchored fusion for cross-platform perception.

Stage 1  language-anchored teacher: product of experts of the zero-shot language expert (CLIP image embedding vs
         platform-neutral class anchors; not fitted to any platform) and a linear appearance expert trained on the
         labelled source platform. A per-object shift-aware gate discounts the source expert by the log-ratio of its
         Mahalanobis distance to the source data and falls back to the language expert.
Stage 2  cross-modal transfer: the teacher pseudo-labels unlabelled target objects (class-balanced, most confident
         half per predicted class) and a geometric expert is fitted on the TARGET platform's own geometric modality
         (depth-shape embedding + viewpoint-normalised descriptor).
Stage 3  label-free admission: the geometric expert's target accuracy is estimated from its cross-validated
         agreement with the appearance-derived pseudo-labels and the teacher's calibrated precision. It joins the
         product of experts only if the estimate exceeds the reliability floor set by the language expert, and is
         weighted by the estimate. Every trained expert carries a per-object shift penalty at deployment.
"""
import numpy as np
import xplat as X
import experts as E
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

C = X.C


def pseudo_select(logp, frac=0.5):
    yh = logp.argmax(1); conf = np.exp(logp.max(1)); keep = []
    for k in range(C):
        ik = np.where(yh == k)[0]
        if len(ik) < 2:
            continue
        thr = np.quantile(conf[ik], 1 - frac); keep += list(ik[conf[ik] >= thr])
    keep = np.array(sorted(keep)); return keep, yh[keep], conf[keep]


class LinearExpert:
    def __init__(self, cols, C_reg=1.0):
        self.cols, self.C_reg = cols, C_reg
    def inputs(self, a, d, g):
        parts = {'a': a, 'd': d, 'g': g}; return np.hstack([parts[c] for c in self.cols])
    def fit(self, a, d, g, y, seed):
        self.clf = LogisticRegression(C=self.C_reg, max_iter=3000, random_state=seed).fit(self.inputs(a, d, g), y)
        return self
    def logits(self, a, d, g):
        return self.clf.decision_function(self.inputs(a, d, g))


class SAGA:
    def __init__(self, text, beta=1.0, frac=0.5, target_expert=('d', 'g'), admission=True, use_shift=True,
                 use_language=True, gate='shift', always_admit=False):
        self.text, self.beta, self.frac = text, beta, frac
        self.target_cols = list(target_expert) if target_expert else None
        self.admission, self.use_shift, self.use_language, self.gate_mode = admission, use_shift, use_language, gate
        self.always_admit = always_admit

    # ------------------------------------------------------------------ fitting
    def fit(self, tr, cal, tgt, seed):
        """tr, cal: (a, d, g, y) source training / calibration; tgt: (a, d, g) unlabelled target objects."""
        a, d, g, y = tr; ac, dc, gc, yc = cal
        self.experts, self.T, self.prior, self.gauss, self.ref, self.kind = [], [], [], [], [], []
        if self.use_language:
            zs = E.ZeroShot(self.text)
            self._add(zs, X.fit_temperature(zs.logits(ac, dc, gc), yc), float((zs.logits(ac, dc, gc).argmax(1) == yc).mean()),
                      None, None, 'language')
        app = LinearExpert(['a']).fit(a, d, g, y, seed)
        G = E.Gaussians(0.1).fit(app.inputs(a, d, g), y)
        self._add(app, X.fit_temperature(app.logits(ac, dc, gc), yc), float((app.logits(ac, dc, gc).argmax(1) == yc).mean()),
                  G, float(np.median(G.dist(app.inputs(ac, dc, gc)))), 'source')
        self.floor = self.prior[0]
        self.n_teacher = len(self.experts)
        self.T_teacher = 1.0
        self.T_teacher = X.fit_temperature(self.mixture(ac, dc, gc, upto=self.n_teacher), yc)
        self.admitted, self.acc_hat, self.cv_agree, self.prec_hat, self.n_pseudo = False, np.nan, np.nan, np.nan, 0
        if self.target_cols is not None and tgt is not None:
            lp_t = self.logp_teacher(*tgt)
            keep, yh, conf = pseudo_select(lp_t, self.frac)
            self.n_pseudo = len(keep); self.prec_hat = float(conf.mean())
            ta, td, tg = (v[keep] for v in tgt)
            ex = LinearExpert(self.target_cols)
            Xp = ex.inputs(ta, td, tg)
            agree = []
            for i_a, i_b in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xp, yh):
                c = LogisticRegression(C=1.0, max_iter=3000, random_state=seed).fit(Xp[i_a], yh[i_a])
                agree.append(float((c.predict(Xp[i_b]) == yh[i_b]).mean()))
            self.cv_agree = float(np.mean(agree))
            # estimated accuracy of the target expert: agreement with pseudo-labels whose precision is prec_hat
            self.acc_hat = self.cv_agree * self.prec_hat + (1 - self.cv_agree) * (1 - self.prec_hat) / (C - 1)
            self.admitted = self.always_admit or (not self.admission) or (self.acc_hat > self.floor)
            if self.admitted:
                ex.fit(ta, td, tg, yh, seed)
                Gt = E.Gaussians(0.1).fit(Xp, yh)
                self._add(ex, X.fit_temperature(ex.logits(ta, td, tg), yh), self.acc_hat, Gt, float(np.median(Gt.dist(Xp))), 'target')
        self.b = np.log(np.asarray(self.prior) + 1e-6)
        return self

    def _add(self, e, T, prior, G, ref, kind):
        self.experts.append(e); self.T.append(T); self.prior.append(prior); self.gauss.append(G); self.ref.append(ref)
        self.kind.append(kind)

    # ------------------------------------------------------------------ inference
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
        """Teacher posterior, temperature-calibrated on the source calibration split."""
        return X.log_softmax_np(self.mixture(a, d, g, upto=self.n_teacher) / self.T_teacher)

    def logp(self, a, d, g, beta=None):
        return X.log_softmax_np(self.mixture(a, d, g, beta))
