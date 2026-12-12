"""Add derived quantities (bootstrap intervals, best-baseline gaps, reversed comparisons) to summary.json.
Usage: python -I derive.py SUMMARY BOOT_JSON EFF_JSON"""
import sys, json, os
import numpy as np
SP, BP, EP = sys.argv[1:4]
CPP = sys.argv[4] if len(sys.argv) > 4 else None
S = json.load(open(SP))
if os.path.exists(BP):
    B = json.load(open(BP)); S['boot'] = B
    for k, v in B.items():
        for f in ('mean', 'lo', 'hi', 'p_le0'):
            S[f'boot:{k}|{f}'] = v[f]
        d_, pair = k.split('|'); a_, b_ = pair.split('-', 1)
        S[f'boot:{d_}|{b_}-{a_}|mean'] = -v['mean']; S[f'boot:{d_}|{b_}-{a_}|lo'] = -v['hi']; S[f'boot:{d_}|{b_}-{a_}|hi'] = -v['lo']
if os.path.exists(EP):
    for k, v in json.load(open(EP)).items():
        S[f'eff|{k}'] = v
DIRS = ['aerial>ground', 'ground>aerial']
CPN_ALL = ['zeroshot', 'wise', 'lp_fused', 'src_mlp', 'coral', 'clip_adapter', 'teacher', 'saga']
_xa = os.path.join(os.path.dirname(os.path.dirname(SP)), 'expert_acc.json')
if os.path.exists(_xa):
    S.update({k: tuple(v) for k, v in json.load(open(_xa)).items()})
if CPP and os.path.exists(CPP):
    CPR = json.load(open(CPP))
    groups = {}
    for k, v in CPR.items():
        d, m, seed, alpha = k.split('|')
        for kk, vv in v.items():
            groups.setdefault(f'{d}|{m}|cp|{alpha}|wcp_cv|{kk}', []).append(vv)
    for k, vals in groups.items():
        S[k] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, len(vals))
LABEL_FREE = ['zeroshot', 'lp_app', 'lp_fused', 'wise', 'clip_adapter', 'src_mlp', 'xplat_src', 'dann', 'coral', 'pseudo', 'im',
              'entropy_gate', 'gate_only', 'teacher', 'saga']
best = {}
for d in DIRS:
    vals = {m: S[f'{d}|{m}|target|f1'][0] for m in LABEL_FREE if f'{d}|{m}|target|f1' in S and S[f'{d}|{m}|target|f1'][2]}
    best[d] = max(vals.values()); S[f'{d}|best_label_free'] = max(vals, key=vals.get)
S['gap_best'] = 100 * max(best[d] - S[f'{d}|saga|target|f1'][0] for d in DIRS)
S['lp_fused_gap'] = 100 * (best['ground>aerial'] - S['ground>aerial|lp_fused|target|f1'][0])
S['wise_gap'] = 100 * (best['aerial>ground'] - S['aerial>ground|wise|target|f1'][0])
for d in DIRS:
    if f'{d}|oracle|target|f1' in S and S[f'{d}|oracle|target|f1'][2]:
        S[f'{d}|oracle_gap'] = 100 * (S[f'{d}|oracle|target|f1'][0] - S[f'{d}|saga|target|f1'][0])
        S[f'{d}|oracle_frac'] = S[f'{d}|saga|target|f1'][0] / S[f'{d}|oracle|target|f1'][0]
for d in DIRS:
    fb = [S[f'{d}|saga_beta|{b}|f1'][0] for b in ('0.0', '0.5', '1.0', '2.0', '4.0') if f'{d}|saga_beta|{b}|f1' in S]
    if fb:
        S[f'{d}|beta_range_le4'] = 100 * (max(fb) - min(fb))
for d in DIRS:
    _g = f'/home/claude/work/cache/saga_gate_{d.replace(">", "2")}.npz'
    if os.path.exists(_g):
        _z = np.load(_g, allow_pickle=True)
        S[f'{d}|saga|shift_med_tgt'] = float(np.median(_z['S'][:, 1])); S[f'{d}|saga|shift_med_src'] = float(np.median(_z['Ss'][:, 1]))
        S[f'{d}|saga|shift_pos_tgt'] = float((_z['S'][:, 1] > 0).mean()); S[f'{d}|saga|shift_pos_src'] = float((_z['Ss'][:, 1] > 0).mean())
_fs = [S[f'{d}|{m}|cp|0.1|fewshot_50|coverage'][0] for d in DIRS for m in CPN_ALL if f'{d}|{m}|cp|0.1|fewshot_50|coverage' in S]
if _fs:
    S['fs50_min'] = min(_fs); S['fs50_max'] = max(_fs); S['fs50_short'] = 100 * (0.9 - min(_fs))
_LANG = ['zeroshot', 'wise', 'teacher', 'saga']
_NOLANG = ['lp_app', 'lp_fused', 'clip_adapter', 'src_mlp', 'xplat_src', 'dann', 'coral', 'pseudo', 'im', 'entropy_gate', 'gate_only']
_g = 'ground>aerial'
S['g2a_lang_maxloss'] = 100 * max(best[_g] - S[f'{_g}|{m}|target|f1'][0] for m in _LANG)
S['g2a_nolang_loss'] = 100 * min(best[_g] - S[f'{_g}|{m}|target|f1'][0] for m in _NOLANG)
_gbp = os.path.join(os.path.dirname(os.path.dirname(SP)), 'gate_bins.json')
if os.path.exists(_gbp):
    _GB = json.load(open(_gbp))
    for d in DIRS:
        for nm, r in (('first', _GB[d][0]), ('last', _GB[d][-1])):
            S[f'{d}|gbin|{nm}|diff'] = r['accS'] - r['accL']; S[f'{d}|gbin|{nm}|size'] = r['size_med']
            S[f'{d}|gbin|{nm}|wS'] = r['wS']
_wz = os.path.join(os.path.dirname(os.path.dirname(SP)), 'cp_post_weights.npz')
if os.path.exists(_wz):
    _W = np.load(_wz)
    for d in DIRS:
        S[f'{d}|wcp|floor_frac'] = float((_W[f'{d}|wc'] <= 1.0001e-3).mean()); S[f'{d}|wcp|ceil_frac'] = float((_W[f'{d}|wt'] >= 999.0).mean())
_DEP = ['dep:depth_noise:0', 'dep:depth_noise:1', 'dep:depth_holes:0', 'dep:depth_holes:1', 'dep:depth_coarse:0', 'dep:depth_coarse:1']
for d in DIRS:
    for m in ('saga', 'saga_noshift', 'lp_fused', 'src_mlp', 'coral', 'teacher', 'wise', 'zeroshot'):
        if f'{d}|{m}|robust|clean|f1' not in S:
            continue
        cl = S[f'{d}|{m}|robust|clean|f1'][0]
        dv = [S[f'{d}|{m}|robust|{k}|f1'][0] for k in _DEP if f'{d}|{m}|robust|{k}|f1' in S]
        if dv:
            S[f'{d}|{m}|dep_drop_max'] = 100 * (cl - min(dv)); S[f'{d}|{m}|dep_f1_min'] = min(dv); S[f'{d}|{m}|dep_f1_max'] = max(dv)
        for grp in ('rgb', 'coupled'):
            k = f'{d}|{m}|robust_mean|{grp}|f1'
            if k in S:
                S[f'{d}|{m}|{grp}_rel_drop'] = 1 - S[k][0] / cl
    wt = [S[f'{d}|saga|robust|{k}|w_target'][0] for k in _DEP if f'{d}|saga|robust|{k}|w_target' in S]
    if wt:
        S[f'{d}|saga|dep_wT_min'] = min(wt); S[f'{d}|saga|dep_wT_max'] = max(wt)
_ext = [S[f'ground>aerial|{m}|external|f1_present'][0] for m in ('src_mlp', 'coral', 'clip_adapter', 'lp_fused', 'dann', 'xplat_src')
        if f'ground>aerial|{m}|external|f1_present' in S and S[f'ground>aerial|{m}|external|f1_present'][2]]
if _ext:
    S['g2a_ext_trained_max'] = max(_ext)
for d in DIRS:
    if f'{d}|yolo|n_gt' in S and f'{d}|yolo|n_imgs' in S:
        S[f'{d}|yolo|gt_per_img'] = S[f'{d}|yolo|n_gt'] / S[f'{d}|yolo|n_imgs']
# regret: largest shortfall (points) from the best label-free method over the two directions
reg = {}
for m in LABEL_FREE:
    ks = [f'{d}|{m}|target|f1' for d in DIRS]
    if all(k in S and S[k][2] for k in ks):
        reg[m] = 100 * max(best[d] - S[f'{d}|{m}|target|f1'][0] for d in DIRS)
        S[f'{m}|regret'] = reg[m]
base_reg = {m: v for m, v in reg.items() if m not in ('saga', 'teacher')}
S['min_baseline_regret'] = min(base_reg.values()); S['min_baseline_regret_method'] = min(base_reg, key=base_reg.get)
# worst-direction macro-F1 per method (robustness across directions)
for m in LABEL_FREE:
    ks = [f'{d}|{m}|target|f1' for d in DIRS]
    if all(k in S and S[k][2] for k in ks):
        S[f'{m}|worst_dir_f1'] = min(S[k][0] for k in ks)
        S[f'{m}|mean_dir_f1'] = float(np.mean([S[k][0] for k in ks]))
# reversed comparisons
rev = {}
for k, v in S.get('comparisons', {}).items():
    d, pair, metric = k.split('|')
    a, b = pair.split('-', 1)
    rk = f'{d}|{b}-{a}|{metric}'
    if rk not in S['comparisons']:
        rev[rk] = dict(v, mean=-v['mean'], t=-v['t'], wins=v['n'] - v['wins'])
S['comparisons'].update(rev)
NAMES = {'wise': 'Zero-shot + LP-A ensemble', 'lp_fused': 'Linear probe, all modalities', 'zeroshot': 'Zero-shot CLIP',
         'teacher': 'SAGA teacher (stage 1)', 'src_mlp': 'Early fusion, source only', 'dann': 'DANN', 'coral': 'Deep CORAL',
         'clip_adapter': 'Residual CLIP adapter', 'lp_app': 'Linear probe, appearance', 'saga_deep': 'SAGA deep variant',
         'saga_noadmit': 'SAGA, geometry always admitted', 'saga_srcgeo': 'SAGA with source geometric expert',
         'pseudo': 'Pseudo-labelling', 'im': 'Information maximisation'}
if 'boot' in S:
    rows = []
    for b in ['zeroshot', 'lp_app', 'lp_fused', 'wise', 'clip_adapter', 'src_mlp', 'dann', 'coral', 'pseudo', 'im', 'saga_deep',
              'teacher', 'saga_noadmit', 'saga_srcgeo']:
        cells = []
        for d in DIRS:
            v = S['boot'].get(f'{d}|saga-{b}')
            if v is None:
                cells += ['--', '--']; continue
            if v['lo'] == 0 and v['hi'] == 0:
                cells += ['identical predictions', '--']; continue
            cells += [f"${100 * v['mean']:+.1f}$ [${100 * v['lo']:+.1f}$, ${100 * v['hi']:+.1f}$]", f"{v['p_le0']:.3f}"]
        rows.append(f'{NAMES[b]} & ' + ' & '.join(cells) + ' \\\\')
    open(os.path.join(os.path.dirname(SP), 'tab_stats_rows.tex'), 'w').write('\n'.join(rows))
def _f(key, pct=True):
    v = S.get(key)
    if v is None or not v[2]:
        return '--'
    return f'{100 * v[0]:.1f}$\\pm${100 * v[1]:.1f}' if pct else f'{v[0]:.2f}'


CPN = {'zeroshot': 'Zero-shot CLIP', 'wise': 'Zero-shot + LP-A ensemble', 'lp_fused': 'Linear probe, all modalities',
       'src_mlp': 'Early fusion, source only', 'coral': 'Deep CORAL', 'clip_adapter': 'Residual CLIP adapter',
       'teacher': 'SAGA teacher (stage 1)', 'saga': 'SAGA (proposed)'}
rows = []
for m in CPN:
    cells = []
    for d in DIRS:
        cells += [_f(f'{d}|{m}|cp|0.1|scp|coverage'), _f(f'{d}|{m}|cp|0.1|scp|size', False),
                  _f(f'{d}|{m}|cp|0.1|wcp_cv|coverage'), _f(f'{d}|{m}|cp|0.1|wcp_cv|full'),
                  _f(f'{d}|{m}|cp|0.1|fewshot_50|coverage'), _f(f'{d}|{m}|cp|0.1|fewshot_50|size', False)]
    rows.append(f'{CPN[m]} & ' + ' & '.join(cells) + ' \\\\')
open(os.path.join(os.path.dirname(SP), 'tab_cp_rows.tex'), 'w').write('\n'.join(rows))
# efficiency table rows
for m in ('saga', 'teacher', 'wise', 'lp_fused', 'src_mlp', 'saga_deep', 'dann', 'coral', 'clip_adapter'):
    tt = [S[f'{d}|{m}|train_time_s'][0] for d in DIRS if f'{d}|{m}|train_time_s' in S and S[f'{d}|{m}|train_time_s'][2]]
    if tt:
        S[f'{m}|train_time_avg'] = float(np.mean(tt))
if os.path.exists(EP):
    E_ = json.load(open(EP))
    def _tt(m):
        v = S.get(f'{m}|train_time_avg'); return '--' if v is None else (f'{v:.1f}' if v < 10 else f'{v:.0f}')
    rows = [f"CLIP ViT-B/32 image encoder (frozen) & {E_['clip_params_M']:.1f}\\,M & {E_['clip_ms_per_crop']:.0f} ms per crop & -- \\\\",
            f"MiDaS v2.1-small depth network (frozen) & {E_['midas_params_M']:.1f}\\,M & {E_['midas_ms_per_image_uav']:.0f} / {E_['midas_ms_per_image_ground']:.0f} ms per UAV / ground image & -- \\\\",
            f"Geometric descriptor & -- & {E_['descriptor_ms_per_object']:.2f} ms per object & -- \\\\", '\\midrule']
    NM = {'saga': 'SAGA (experts and gate)', 'teacher': 'SAGA teacher (stage 1)', 'wise': 'Zero-shot + LP-A ensemble',
          'lp_fused': 'Linear probe, all modalities', 'src_mlp': 'Early fusion network', 'saga_deep': 'SAGA deep variant'}
    for m, nm in NM.items():
        if f'{m}_us_per_object' in E_:
            npar = E_.get(f'{m}_params'); gs = E_.get(f'{m}_gate_stats')
            pc = f'{npar:,}' + (f' (+{gs / 1e6:.2f}\\,M)' if gs else '')
            rows.append(f"{nm} & {pc} & {E_[f'{m}_us_per_object']:.1f} \\textmu s per object & {_tt(m)} s \\\\")
    open(os.path.join(os.path.dirname(SP), 'tab_eff_rows.tex'), 'w').write('\n'.join(rows))
json.dump(S, open(SP, 'w'), indent=0, default=float)
print('derived; best label-free:', {d: S[f'{d}|best_label_free'] for d in DIRS}, 'gap_best %.2f lp_fused_gap %.2f wise_gap %.2f' % (S['gap_best'], S['lp_fused_gap'], S['wise_gap']), 'regret', {m: round(v, 2) for m, v in sorted(reg.items(), key=lambda t: t[1])})
