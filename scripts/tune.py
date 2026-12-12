"""Fair tuning of the baselines: every baseline with hyper-parameters receives the development budget that SAGA had,
i.e. its configuration is selected on the labelled target calibration splits of seeds 0 and 1 (mean macro-F1), separately
for each transfer direction. Usage: python -I tune.py OUT_JSON --dirs aerial>ground --methods m1,m2"""
import sys, os, json, time, argparse
import numpy as np
sys.path.insert(0, '/home/claude/work/scripts')
import xplat as X
import runlib as R

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--dirs', default='aerial>ground,ground>aerial')
ap.add_argument('--methods', required=True)
args = ap.parse_args()


GRIDS = {
    'lp_app': [dict(C=c) for c in (0.01, 0.1, 1.0, 10.0)],
    'lp_fused': [dict(C=c) for c in (0.01, 0.1, 1.0, 10.0)],
    'wise': [dict(C=c, w=float(w)) for c in (0.1, 1.0) for w in np.round(np.arange(0, 1.01, 0.1), 1)],
    'clip_adapter': [dict(alpha=al, epochs=ep) for al in (0.1, 0.2, 0.5) for ep in (10, 30)],
    'src_mlp': [dict(epochs=ep, wd=wd) for ep in (10, 30) for wd in (1e-4, 1e-2)],
    'dann': [dict(adv_w=w, lr=lr) for w in (0.1, 0.3, 1.0) for lr in (3e-4, 1e-3)],
    'coral': [dict(coral_w=w, lr=lr) for w in (0.1, 1.0, 10.0) for lr in (3e-4, 1e-3)],
    'pseudo': [dict(pl_thr=t, pl_w=w) for t in (0.7, 0.8, 0.9, 0.95) for w in (0.3, 1.0)],
    'im': [dict(im_w=w, lr=lr) for w in (0.1, 0.3, 1.0) for lr in (3e-4, 1e-3)],
    'transclip_zs': [dict(lam=l, n_neighbors=k) for l in (0.5, 1.0, 2.0) for k in (3, 10)],
    'tda': [dict(alpha=a, beta=b, neg=n) for (a, b) in ((1.0, 3.0), (2.0, 5.0), (5.0, 5.0)) for n in (True, False)],
    'mt_adv': [dict(thr=t, adv_w=w) for t in (0.8, 0.9) for w in (0.1, 1.0)],
    'xview': [dict(lam_con=l, thr=t) for l in (0.1, 0.5) for t in (0.8, 0.9)],
}
import run_rev as RR  # reuses train_rev with TUNED patched below
bank = RR.bank
res = json.load(open(args.out)) if os.path.exists(args.out) else {}
t0 = time.time()
for dirn in args.dirs.split(','):
    s_dom, t_dom = dirn.split('>')
    src = bank.idx(s_dom, 'train'); cal = bank.idx(s_dom, 'cal'); tc = bank.idx(t_dom, 'cal')
    for m in args.methods.split(','):
        for ci, cfg in enumerate(GRIDS[m]):
            for seed in (0, 1):
                k = f'{dirn}|{m}|{ci}|{seed}'
                if k in res:
                    continue
                RR.TUNED[f'{dirn}|{m}'] = {'cfg': cfg}
                ts = time.time()
                run = RR.train_rev(m + '_t', src, bank.natural_pool(t_dom, seed), seed, s_dom, t_dom, dirn)
                lc, _ = run.raw(*R.feats(cal)); T = X.fit_temperature(lc, bank.y[cal])
                l, _ = run.raw(*R.feats(tc)); lp = X.log_softmax_np(l / T)
                mm = X.metrics(lp, bank.y[tc])
                res[k] = dict(cfg=cfg, f1=mm['f1'], acc=mm['acc'], ece=mm['ece'])
                print(f'{k} {cfg} tcal f1 {mm["f1"]:.4f} ({time.time() - ts:.1f}s, {time.time() - t0:.0f}s)', flush=True)
                json.dump(res, open(args.out, 'w'), indent=0)
print('done')
