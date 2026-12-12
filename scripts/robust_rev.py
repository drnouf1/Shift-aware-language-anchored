"""Gate comparison under every sensor degradation (type x severity): shift-aware gate, fixed accuracy priors
(beta = 0), uniform and entropy weights for the same experts, with mean expert weights.
Usage: python -I robust_rev.py OUT_JSON"""
import sys, os, json, pickle
import numpy as np
sys.path.insert(0, '/home/claude/work/scripts')
import xplat as X
import runlib as R
import revlib as V

OUT = sys.argv[1]
bank = R.init()
rob = dict(np.load(f'{X.CACHE}/feats_robust.npz'))
names = sorted(set(k.rsplit(':', 1)[0] for k in rob if k.endswith(':ids')))
STORE = {'main': '/home/claude/work/cache/runners_final', 'rev': '/home/claude/work/cache/runners_rev'}
METHODS = {'main': ['saga', 'saga_noshift', 'saga_uniform', 'saga_entropy', 'saga_noadmit', 'teacher', 'teacher_static',
                    'experts_uniform', 'zeroshot', 'wise', 'lp_fused', 'src_mlp', 'coral', 'clip_adapter'],
           'rev': ['saga_kappa', 'saga_force_noshift', 'saga_force_uniform', 'saga_force_entropy', 'saga_kappa_noshift',
                   'saga_kappa_uniform', 'saga_kappa_entropy', 'wise_t', 'lp_fused_t', 'transclip_zs', 'tda', 'mt_adv']}
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for dirn in ('aerial>ground', 'ground>aerial'):
    s_dom, t_dom = dirn.split('>')
    te = bank.idx(t_dom, 'test')
    for seed in range(5):
        for st, path in STORE.items():
            p = f'{path}/{dirn.replace(">", "2")}_{seed}.pkl'
            if not os.path.exists(p):
                continue
            runners = pickle.load(open(p, 'rb'))
            for m in METHODS[st]:
                key = f'{dirn}|{m}|{seed}'
                if m not in runners or key in res:
                    continue
                run = runners[m]; T = run.T; rr = {}
                for nm in ['clean'] + names:
                    if nm == 'clean':
                        ids = rob[names[0] + ':ids']; ids = ids[np.isin(ids, te)]
                        a, d, g = R.feats(ids)
                    else:
                        ids = rob[nm + ':ids']; keep = np.isin(ids, te); ids = ids[keep]
                        a = X.l2n(rob[nm + ':f_rgb'][keep]) if (nm + ':f_rgb') in rob else bank.a[ids]
                        d = X.l2n(rob[nm + ':f_dep'][keep]) if (nm + ':f_dep') in rob else bank.d[ids]
                        g = bank.norm_geo(rob[nm + ':geo'][keep], t_dom)
                    l, _ = run.raw(a, d, g); lp = X.log_softmax_np(l / T)
                    mm = X.metrics(lp, bank.y[ids]); r = dict(f1=mm['f1'], acc=mm['acc'], ece=mm['ece'])
                    o = run.obj
                    if hasattr(o, 'kind') and hasattr(o, 'weights'):
                        w = o.weights(a, d, g)
                        for j, kd in enumerate(o.kind):
                            r['w_' + kd] = float(w[:, j].mean())
                        if hasattr(o, 'shift_scores'):
                            S = o.shift_scores(a, d, g)
                            for j, kd in enumerate(o.kind):
                                r['s_' + kd] = float(np.median(S[:, j]))
                    rr[nm] = r
                res[key] = rr
                drops = [rr['clean']['f1'] - rr[n]['f1'] for n in names if n.startswith('dep:')]
                print(key, f"clean {rr['clean']['f1']:.4f} max depth drop {max(drops):.4f}", flush=True)
                json.dump(res, open(OUT, 'w'))
print('done')
