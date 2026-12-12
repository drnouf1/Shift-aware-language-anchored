"""Revision experiments: recent label-free methods, fairly tuned baselines and SAGA variants, plus re-evaluation of the
runners stored by run_main.py on the confirmation benchmark. Stores per-seed predictions for every method (target test,
target calibration, source calibration and confirmation sets) for cluster-level bootstrap and conformal analyses.
Usage: python -I run_rev.py OUT_JSON --dirs aerial>ground --methods m1,m2 [--tuned tuned.json] [--seeds 5]"""
import sys, os, json, time, pickle, argparse
import numpy as np, torch
sys.path.insert(0, '/home/claude/work/scripts')
import xplat as X
import runlib as R
import revlib as V

bank = R.init()
CONF = V.Confirm(bank) if os.path.exists(f'{X.CACHE}/feats_confirm.npz') else None
TUNED = {}
feats = R.feats

SAGA_VARIANTS = {
    'saga_rep': dict(),                                             # SAGA2 with defaults (must equal 'saga')
    'saga_kappa': dict(admission='kappa', folds='image'),           # complementarity-aware admission (revision)
    'saga_imgfold': dict(folds='image'),                            # submitted rule, image-grouped folds
    'saga_nosigma': dict(target_expert=('d', 'gnosigma')),
    'saga_g2d': dict(target_expert=('g2d',)),
    'saga_gonly': dict(target_expert=('g',)),
    'saga_donly': dict(target_expert=('d',)),
    'saga_d_g2d': dict(target_expert=('d', 'g2d')),
    'saga_force_nosigma': dict(target_expert=('d', 'gnosigma'), admission='none'),
    'saga_force_g2d': dict(target_expert=('g2d',), admission='none'),
    'saga_force_gonly': dict(target_expert=('g',), admission='none'),
    'saga_force_donly': dict(target_expert=('d',), admission='none'),
    'saga_force_d_g2d': dict(target_expert=('d', 'g2d'), admission='none'),
    'saga_noise': dict(noise_target=True),                          # negative control, submitted rule
    'saga_kappa_noise': dict(admission='kappa', folds='image', noise_target=True),
    'saga_force_noshift': dict(admission='none', use_shift=False),  # three experts, fixed priors
    'saga_force_uniform': dict(admission='none', gate='uniform'),
    'saga_force_entropy': dict(admission='none', gate='entropy'),
    'saga_kappa_noshift': dict(admission='kappa', folds='image', use_shift=False),
    'saga_kappa_uniform': dict(admission='kappa', folds='image', gate='uniform'),
    'saga_kappa_entropy': dict(admission='kappa', folds='image', gate='entropy'),
}


def cfg_of(name, dirn):
    base = name[:-2] if name.endswith('_t') else name
    return TUNED.get(f'{dirn}|{base}', {}).get('cfg', {}) if name.endswith('_t') else {}


def train_rev(name, src, tgt, seed, src_dom, tgt_dom, dirn):
    ytr = bank.y[src]; cfg = cfg_of(name, dirn); base = name[:-2] if name.endswith('_t') else name
    if base in ('lp_app', 'lp_fused'):
        cols = 'a' if base == 'lp_app' else 'ag'
        Xs = bank.a[src] if cols == 'a' else np.hstack(feats(src))
        return V.RRunner('lp', X.fit_logreg(Xs, ytr, seed, C_reg=cfg.get('C', 1.0)), seed, cols=cols)
    if base == 'wise':
        return V.RRunner('wise_w', X.fit_logreg(bank.a[src], ytr, seed, C_reg=cfg.get('C', 1.0)), seed, w=cfg.get('w', 0.5))
    if base == 'transclip_zs':
        return V.RRunner('transclip_zs', None, seed, **cfg)
    if base == 'transclip_wise':
        return V.RRunner('transclip_wise', X.fit_logreg(bank.a[src], ytr, seed, C_reg=1.0), seed, **cfg)
    if base == 'tda':
        kw = {}
        if cfg:
            kw = dict(pos=(3, cfg['alpha'], cfg['beta']), neg_enabled=cfg['neg'])
        return V.RRunner('tda', None, seed, **kw)
    if base in ('src_mlp', 'dann', 'coral', 'pseudo', 'im'):
        m = {'src_mlp': 'src'}.get(base, base)
        return V.RRunner('early', V.train_baseline2(m, bank, src, tgt, seed, **cfg), seed)
    if base == 'mt_adv':
        return V.RRunner('early', V.train_mean_teacher(bank, src, tgt, seed, **cfg), seed)
    if base == 'xview':
        return V.RRunner('xplat_app', V.train_xview(bank, src, tgt, seed, **cfg), seed)
    if base == 'clip_adapter':   # residual ratio and epochs exposed for tuning (defaults: 0.2, 30)
        net = train_adapter_alpha(src, tgt, seed, cfg.get('alpha', 0.2), cfg.get('epochs', 30))
        return V.RRunner('xplat_app', net, seed)
    if base in SAGA_VARIANTS:
        cal = bank.idx(src_dom, 'cal')
        model = V.SAGA2(bank.text, **SAGA_VARIANTS[base]).fit((*feats(src), ytr), (*feats(cal), bank.y[cal]), feats(tgt), seed,
                                                            tgt_groups=bank.df['img'].values[tgt])
        return V.RRunner('saga2', model, seed)
    raise ValueError(name)


def train_adapter_alpha(src, tgt, seed, alpha, epochs):
    c = X.XPlatConfig(use_geo=False, align=False, contrast=False, epochs=epochs)
    torch.manual_seed(seed); rs = np.random.RandomState(seed)
    # identical to xplat.train_xplat except for the residual ratio of the appearance adapter
    orig = X.XPlat.__init__
    def init(self, text, alpha_=alpha, scale=30.0, h=256):
        orig(self, text, alpha=alpha_, scale=scale, h=h)
    X.XPlat.__init__ = init
    try:
        net = X.train_xplat(bank, src, tgt, seed, c)
    finally:
        X.XPlat.__init__ = orig
    return net


def metr(lp, y, labels=None):
    m = X.metrics(lp, y)
    if labels is not None:
        m['f1_present'] = X.macro_f1_subset(lp, y, labels)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--dirs', default='aerial>ground,ground>aerial'); ap.add_argument('--methods', required=True)
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--tuned', default='/home/claude/work/results/tuned.json')
    ap.add_argument('--rdir', default='/home/claude/work/cache/runners_final')
    ap.add_argument('--save_runners', default='/home/claude/work/cache/runners_rev')
    args = ap.parse_args()
    os.makedirs(args.save_runners, exist_ok=True)
    if os.path.exists(args.tuned):
        TUNED.update(json.load(open(args.tuned)))
    run_loop(args)


def run_loop(args):
    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    pred_path = args.out.replace('.json', '_preds.npz')
    preds = dict(np.load(pred_path)) if os.path.exists(pred_path) else {}
    t0 = time.time()
    for dirn in args.dirs.split(','):
        src_dom, tgt_dom = dirn.split('>')
        src = bank.idx(src_dom, 'train'); cal = bank.idx(src_dom, 'cal'); te = bank.idx(tgt_dom, 'test'); tc = bank.idx(tgt_dom, 'cal')
        for seed in range(args.seed0, args.seed0 + args.seeds):
            tgt = bank.natural_pool(tgt_dom, seed)
            rp = f'{args.rdir}/{dirn.replace(">", "2")}_{seed}.pkl'
            stored = pickle.load(open(rp, 'rb')) if os.path.exists(rp) else {}
            sp = f'{args.save_runners}/{dirn.replace(">", "2")}_{seed}.pkl'
            saved = pickle.load(open(sp, 'rb')) if os.path.exists(sp) else {}
            for name in args.methods.split(','):
                key = f'{dirn}|{name}|{seed}'
                if key in results:
                    continue
                ts = time.time()
                if name in stored:
                    run = stored[name]; T = run.T; t_train = 0.0
                else:
                    run = train_rev(name, src, tgt, seed, src_dom, tgt_dom, dirn); t_train = time.time() - ts
                    lc, _ = run.raw(*feats(cal)); T = X.fit_temperature(lc, bank.y[cal]); run.T = T
                    saved[name] = run
                res = {'T': float(T), 'train_time_s': t_train}
                outs = {}
                for tag, idx in (('target', te), ('tcal', tc), ('scal', cal)):
                    l, _ = run.raw(*feats(idx)); lp = X.log_softmax_np(l / T); outs[tag] = lp
                    res[tag] = metr(lp, bank.y[idx])
                if dirn == 'aerial>ground':   # original KITTI test restricted to the three classes of the confirmation set
                    m3 = np.isin(bank.y[te], [0, 1, 2])
                    res['target3'] = metr(outs['target'][m3], bank.y[te][m3], [0, 1, 2])
                if CONF is not None:
                    for cd in V.CONF_OF[dirn]:
                        S = CONF.sets[cd]
                        l, _ = run.raw(S['a'], S['d'], S['g']); lp = X.log_softmax_np(l / T); outs[cd] = lp
                        res[cd] = metr(lp, S['y'], S['labels'])
                for tag, lp in outs.items():
                    preds[f'{dirn}|{name}|{seed}|{tag}'] = lp.astype(np.float32)
                o = run.obj
                if isinstance(o, V.SAGA2) or (hasattr(o, 'admitted') and hasattr(o, 'acc_hat')):
                    info = dict(admitted=bool(o.admitted), acc_hat=float(o.acc_hat), cv_agree=float(o.cv_agree),
                                prec_hat=float(o.prec_hat), n_pseudo=int(o.n_pseudo), floor=float(o.floor),
                                priors=[float(v) for v in o.prior], kinds=list(o.kind))
                    if isinstance(o, V.SAGA2):
                        info['kappa'] = o.kappa
                        # standalone accuracy of the (possibly rejected) target expert, refitted for the diagnostic
                        if o.target_cols is not None:
                            ex = V.ColExpert(o.target_cols, noise=o.noise_target)
                            pa, pd_, pg = (v[o.pseudo_idx] for v in feats(tgt))
                            ex.fit(pa, pd_, pg, o.pseudo_y, seed)
                            info['expert_acc_target'] = float((ex.logits(*feats(te)).argmax(1) == bank.y[te]).mean())
                            info['expert_f1_target'] = float(X.macro_f1_subset(X.log_softmax_np(ex.logits(*feats(te))), bank.y[te], list(range(X.C))))
                            info['pseudo_prec_true'] = float((o.pseudo_y == bank.y[tgt][o.pseudo_idx]).mean())
                            info['oof_acc_true'] = float((o.oof == bank.y[tgt][o.pseudo_idx]).mean())
                            if CONF is not None:
                                for cd in V.CONF_OF[dirn]:
                                    S = CONF.sets[cd]
                                    info[f'expert_acc_{cd}'] = float((ex.logits(S['a'], S['d'], S['g']).argmax(1) == S['y']).mean())
                    res['saga'] = info
                results[key] = res
                msg = f"{key}: tgt f1 {res['target']['f1']:.4f} tcal f1 {res['tcal']['f1']:.4f}"
                if CONF is not None:
                    msg += ' | ' + ' '.join(f"{cd} f1p {res[cd]['f1_present']:.4f}" for cd in V.CONF_OF[dirn])
                if 'saga' in res:
                    msg += f" | adm {res['saga']['admitted']} acc_hat {res['saga']['acc_hat']:.3f}"
                print(msg + f' ({time.time() - ts:.1f}s, total {time.time() - t0:.0f}s)', flush=True)
                json.dump(results, open(args.out, 'w'))
                np.savez_compressed(pred_path, **preds)
            pickle.dump(saved, open(sp, 'wb'))
    print('done', time.time() - t0)


if __name__ == '__main__':
    main()
