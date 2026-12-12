"""Main bidirectional cross-platform experiments (aerial <-> ground) with multiple seeds.
Trains every method once per (direction, seed), evaluates several fusion rules from shared models, and stores
the trained runners so that robustness and detection can be evaluated later without retraining.
Usage: python -I run_main.py OUT_JSON [--seeds 5] [--quick] [--dirs aerial>ground,ground>aerial]
"""
import sys, os, time, json, argparse, pickle
import numpy as np, torch
sys.path.insert(0, '/home/claude/work/scripts')
import xplat as X

ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--seed0', type=int, default=0)
ap.add_argument('--quick', action='store_true'); ap.add_argument('--dirs', default='aerial>ground,ground>aerial')
ap.add_argument('--train', default='all'); ap.add_argument('--runner_dir', default=f'{X.CACHE}/runners')
args = ap.parse_args()
os.makedirs(args.runner_dir, exist_ok=True)

import runlib as R
bank = R.init(8 if args.quick else 30)
TRAIN = ['zeroshot', 'lp_app', 'lp_fused', 'wise', 'experts_uniform', 'teacher_static', 'teacher', 'saga', 'saga_noadmit',
         'saga_noshift', 'saga_entropy', 'saga_uniform', 'saga_jointT', 'saga_nolang', 'saga_srcgeo',
         'src_mlp', 'dann', 'coral', 'pseudo', 'im', 'clip_adapter', 'xplat_src', 'saga_deep', 'oracle']
if args.train != 'all':
    TRAIN = args.train.split(',')
feats = R.feats


results = json.load(open(args.out)) if os.path.exists(args.out) else {}
pred_path = args.out.replace('.json', '_preds.npz')
preds = dict(np.load(pred_path)) if os.path.exists(pred_path) else {}
t0 = time.time()
for dirn in args.dirs.split(','):
    src_dom, tgt_dom = dirn.split('>')
    src = bank.idx(src_dom, 'train')
    for seed in range(args.seed0, args.seed0 + args.seeds):
        tgt = bank.natural_pool(tgt_dom, seed)
        rpath = f'{args.runner_dir}/{dirn.replace(">", "2")}_{seed}.pkl'
        runners = pickle.load(open(rpath, 'rb')) if os.path.exists(rpath) else {}
        for name in TRAIN:
            if f'{dirn}|{name}|{seed}' in results:
                continue
            ts = time.time()
            group = R.train(name, src, tgt, seed, src_dom, tgt_dom)
            t_train = time.time() - ts
            for mname, run in group.items():
                te = time.time()
                res, outs, T = R.evaluate(mname, run, src_dom, tgt_dom, seed)
                res['train_time_s'] = t_train; res['eval_time_s'] = time.time() - te
                if run.kind == 'shift':
                    z_t = X.xplat_outputs(run.obj, *feats(bank.idx(tgt_dom, 'test')))
                    z_s = X.xplat_outputs(run.obj, *feats(bank.idx(src_dom, 'test')))
                    w, sA, sG = run.gate.weights(z_t[2], z_t[3]); ws, sAs, sGs = run.gate.weights(z_s[2], z_s[3])
                    res['gate'] = dict(target_wA=float(w[:, 0].mean()), source_wA=float(ws[:, 0].mean()),
                                       target_sA=float(np.median(sA)), target_sG=float(np.median(sG)),
                                       source_sA=float(np.median(sAs)), source_sG=float(np.median(sGs)),
                                       bA=float(run.gate.b[0]), bG=float(run.gate.b[1]))
                    if mname == 'xplat_full':
                        cal = bank.idx(src_dom, 'cal'); z_c = X.xplat_outputs(run.obj, *feats(cal))
                        sens = {}
                        for beta in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
                            wc, _, _ = run.gate.weights(z_c[2], z_c[3], beta)
                            Tb = X.fit_temperature(X.fuse_np(z_c[0], z_c[1], wc), bank.y[cal])
                            wt, _, _ = run.gate.weights(z_t[2], z_t[3], beta)
                            sens[str(beta)] = X.metrics(X.log_softmax_np(X.fuse_np(z_t[0], z_t[1], wt) / Tb), bank.y[bank.idx(tgt_dom, 'test')])
                        res['beta_sens'] = sens
                        if seed == 0:
                            np.savez_compressed(f'{X.CACHE}/gate_{dirn.replace(">", "2")}.npz', w=w, sA=sA, sG=sG, ws=ws, sAs=sAs,
                                                sGs=sGs, y=bank.y[bank.idx(tgt_dom, 'test')], ys=bank.y[bank.idx(src_dom, 'test')],
                                                lpt=outs['target'][0])
                if run.kind == 'saga':
                    o = run.obj; te_t = bank.idx(tgt_dom, 'test'); te_s = bank.idx(src_dom, 'test')
                    wt = o.weights(*feats(te_t)); ws = o.weights(*feats(te_s))
                    res['saga'] = dict(admitted=bool(o.admitted), acc_hat=float(o.acc_hat), cv_agree=float(o.cv_agree),
                                       prec_hat=float(o.prec_hat), n_pseudo=int(o.n_pseudo), floor=float(o.floor),
                                       priors=[float(v) for v in o.prior], kinds=list(o.kind),
                                       w_target=[float(v) for v in wt.mean(0)], w_source=[float(v) for v in ws.mean(0)])
                    if mname == 'saga':
                        cal = bank.idx(src_dom, 'cal'); sens = {}
                        for beta in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
                            Tb = X.fit_temperature(o.mixture(*feats(cal), beta), bank.y[cal])
                            sens[str(beta)] = X.metrics(X.log_softmax_np(o.mixture(*feats(te_t), beta) / Tb), bank.y[te_t])
                        res['beta_sens'] = sens
                        if seed == 0:
                            S = o.shift_scores(*feats(te_t)); Ss = o.shift_scores(*feats(te_s))
                            np.savez_compressed(f'{X.CACHE}/saga_gate_{dirn.replace(">", "2")}.npz', w=wt, ws=ws, S=S, Ss=Ss,
                                                y=bank.y[te_t], ys=bank.y[te_s], lpt=outs['target'][0], kinds=np.array(o.kind))
                if seed == 0:
                    preds[f'{dirn}|{mname}'] = outs['target'][0]
                run.T = T
                runners[mname] = run
                results[f'{dirn}|{mname}|{seed}'] = res
                print(f'{dirn}|{mname}|{seed}: tgt acc {res["target"]["acc"]:.3f} f1 {res["target"]["f1"]:.3f} '
                      f'ece {res["target"]["ece"]:.3f} | src f1 {res["source"]["f1"]:.3f} | ext f1p {res["external"]["f1_present"]:.3f} | '
                      f'cp90 scp {res["cp"]["0.1"]["scp"]["coverage"]:.3f} fs50 {res["cp"]["0.1"]["fewshot_50"]["coverage"]:.3f} '
                      f'| train {t_train:.0f}s eval {res["eval_time_s"]:.0f}s total {time.time() - t0:.0f}s', flush=True)
            json.dump(results, open(args.out, 'w'))
            pickle.dump(runners, open(rpath, 'wb'))
            np.savez_compressed(pred_path, **preds)
print('done', time.time() - t0)
