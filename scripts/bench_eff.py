"""Per-component CPU latency and parameter counts (single thread). Usage: python -I bench_eff.py RUNNER_PKL OUT_JSON"""
import sys, time, json, pickle
import numpy as np, torch, cv2
sys.path.insert(0, '/home/claude/work/scripts')
torch.set_num_threads(1)
import runlib as R
import extract as EXT
import xplat as X

bank = R.init()
out = {}
# frozen encoders
m, _ = EXT.clip()
x = torch.randn(32, 3, 224, 224)
with torch.no_grad():
    m.encode_image(x[:4]); t = time.time(); m.encode_image(x); out['clip_ms_per_crop'] = 1000 * (time.time() - t) / 32
out['clip_params_M'] = sum(p.numel() for p in m.visual.parameters()) / 1e6
md = EXT.midas()
for W, H, nm in [(512, 288, 'uav'), (512, 160, 'ground')]:
    z = torch.randn(1, 3, H, W)
    with torch.no_grad():
        md(z); t = time.time()
        for _ in range(5): md(z)
    out[f'midas_ms_per_image_{nm}'] = 1000 * (time.time() - t) / 5
out['midas_params_M'] = sum(p.numel() for p in md.parameters()) / 1e6
# geometric descriptor
D = np.random.rand(765, 1360).astype(np.float32); boxes = [[100 + 10 * i, 200, 30, 40] for i in range(50)]
t = time.time(); EXT.geometry(D, boxes, boxes); out['descriptor_ms_per_object'] = 1000 * (time.time() - t) / 50
# heads
runners = pickle.load(open(sys.argv[1], 'rb'))
te = bank.idx('ground', 'test')
a, d, g = R.feats(te)
for mname in ('saga', 'teacher', 'wise', 'lp_fused', 'src_mlp', 'saga_deep'):
    if mname not in runners:
        continue
    run = runners[mname]
    run.raw(a[:10], d[:10], g[:10]); t = time.time()
    for _ in range(3):
        run.raw(a, d, g)
    out[f'{mname}_us_per_object'] = 1e6 * (time.time() - t) / (3 * len(te))
    o = run.obj
    if mname in ('saga', 'teacher'):
        npar = 0
        for e in o.experts:
            if hasattr(e, 'clf'):
                npar += e.clf.coef_.size + e.clf.intercept_.size
        out[f'{mname}_params'] = int(npar)
        ng = 0
        for G in o.gauss:
            if G is not None:  # lower-triangular whitening matrix, whitened class means, reference median
                q = G.W.shape[0]; ng += q * (q + 1) // 2 + G.muW.size + 1
        out[f'{mname}_gate_stats'] = int(ng)
    elif hasattr(o, 'parameters'):
        out[f'{mname}_params'] = int(sum(p.numel() for p in o.parameters()))
    elif hasattr(o, 'coef_'):
        out[f'{mname}_params'] = int(o.coef_.size + o.intercept_.size)
json.dump(out, open(sys.argv[2], 'w'), indent=1)
print(json.dumps(out, indent=1))
