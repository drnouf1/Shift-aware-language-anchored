"""LaTeX rows and a summary of numbers for the revised manuscript.
Usage: python -I rev_tables.py RESDIR OUTDIR"""
import sys, json, os
import numpy as np

RD, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)


def load(n):
    p = os.path.join(RD, n)
    return json.load(open(p)) if os.path.exists(p) else {}


MAIN = {**load('final_a2g.json'), **load('final_g2a.json')}
REV = {**load('rev_a2g.json'), **load('rev_g2a.json')}
TUN = load('tuned.json'); BOOT = load('boot_rev.json'); CPX = load('cp_rev.json'); ADM = load('admission_diag.json')
ROB = load('robust_rev.json'); DET = load('det_rev.json'); CPP = load('cp_post.json')
DIRS = ['aerial>ground', 'ground>aerial']
S = {}


def agg(src, d, m, path):
    v = []
    for s in range(5):
        r = src.get(f'{d}|{m}|{s}')
        if r is None:
            continue
        x = r
        try:
            for p in path:
                x = x[p]
        except (KeyError, TypeError):
            continue
        v.append(x)
    if not v:
        return (np.nan, np.nan, 0)
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v))


def f(ms, sc=100, dec=1, sd=True, bold=False):
    m, s, n = ms
    if n == 0 or m != m:
        return '--'
    t = f'{m * sc:.{dec}f}' + (f'$\\pm${s * sc:.{dec}f}' if sd else '')
    return f'\\textbf{{{t}}}' if bold else t


# ------------------------------------------------------------------------------------------- reproduction check
ORIG = {}
for fn in ('final_a2g.json', 'final_g2a.json'):
    p = f'/home/claude/work/results/{fn}'
    if os.path.exists(p):
        ORIG.update(json.load(open(p)))
mx = 0.0; nval = 0
for k, v in ORIG.items():
    if k in MAIN:
        for key in ('f1', 'acc', 'ece'):
            mx = max(mx, abs(v['target'][key] - MAIN[k]['target'][key])); nval += 1
S['repro_max_abs_diff'] = mx; S['repro_n'] = nval

# ------------------------------------------------------------------------------------------- tuned baselines and recent methods
NAMES = {'lp_app': 'Linear probe, appearance (LP-A)', 'lp_fused': 'Linear probe, all modalities (LP-AG)',
         'wise': 'Zero-shot + LP-A ensemble', 'clip_adapter': 'Residual CLIP adapter', 'src_mlp': 'Early fusion, source only',
         'dann': 'Early fusion + DANN', 'coral': 'Early fusion + Deep CORAL', 'pseudo': 'Early fusion + pseudo-labels',
         'im': 'Early fusion + information maximisation', 'transclip_zs': 'TransCLIP (zero-shot transduction)',
         'transclip_wise': 'TransCLIP on the zero-shot + LP-A ensemble', 'tda': 'TDA (training-free dynamic adapter)',
         'mt_adv': 'Mean teacher + adversarial alignment', 'xview': 'Cross-view contrastive VLM adapter',
         'teacher': 'SAGA teacher (stage 1)', 'saga': 'SAGA, submitted admission rule', 'saga_kappa': 'SAGA-$\\kappa$, revised admission rule',
         'zeroshot': 'Zero-shot CLIP (language anchors)', 'oracle': 'Target oracle (supervised on target)'}
CFGFMT = {'lp_app': lambda c: f"$C$={c['C']:g}", 'lp_fused': lambda c: f"$C$={c['C']:g}",
          'wise': lambda c: f"$C$={c['C']:g}, $w$={c['w']:g}", 'clip_adapter': lambda c: f"$\\alpha$={c['alpha']:g}, {c['epochs']} ep.",
          'src_mlp': lambda c: f"{c['epochs']} ep., wd={c['wd']:g}", 'dann': lambda c: f"$\\lambda$={c['adv_w']:g}, lr={c['lr']:g}",
          'coral': lambda c: f"$\\lambda$={c['coral_w']:g}, lr={c['lr']:g}", 'pseudo': lambda c: f"$\\tau$={c['pl_thr']:g}, $\\lambda$={c['pl_w']:g}",
          'im': lambda c: f"$\\lambda$={c['im_w']:g}, lr={c['lr']:g}", 'transclip_zs': lambda c: f"$\\lambda$={c['lam']:g}, $k$={c['n_neighbors']}",
          'tda': lambda c: f"$\\alpha$={c['alpha']:g}, $\\beta$={c['beta']:g}, neg.={'on' if c['neg'] else 'off'}",
          'mt_adv': lambda c: f"$\\tau$={c['thr']:g}, $\\lambda$={c['adv_w']:g}", 'xview': lambda c: f"$\\lambda$={c['lam_con']:g}, $\\tau$={c['thr']:g}"}
STORED = {'lp_app', 'lp_fused', 'wise', 'clip_adapter', 'src_mlp', 'dann', 'coral', 'pseudo', 'im', 'zeroshot', 'teacher', 'saga', 'oracle'}
rows = []
groups = [('Baselines of the submission: default configuration $\\rightarrow$ configuration tuned on the target calibration splits',
           ['lp_app', 'lp_fused', 'wise', 'clip_adapter', 'src_mlp', 'dann', 'coral', 'pseudo', 'im']),
          ('Recent label-free transfer methods on the same frozen features: default $\\rightarrow$ tuned',
           ['transclip_zs', 'tda', 'mt_adv', 'xview', 'transclip_wise']),
          ('Proposed (configuration frozen before the five-seed runs)', ['teacher', 'saga', 'saga_kappa'])]
for gname, ms in groups:
    rows.append(f'\\multicolumn{{7}}{{l}}{{\\emph{{{gname}}}}} \\\\')
    for m in ms:
        cells = []
        for d in DIRS:
            dflt = agg(REV, d, m, ['target', 'f1'])
            tuned = agg(REV, d, m + '_t', ['target', 'f1'])
            S[f'{d}|{m}|test_f1'] = dflt; S[f'{d}|{m}_t|test_f1'] = tuned
            cfg = TUN.get(f'{d}|{m}', {}).get('cfg')
            cells += [f(dflt), f(tuned) if tuned[2] else '--', CFGFMT[m](cfg) if (cfg and m in CFGFMT) else '--']
        rows.append(f'\\quad {NAMES[m]} & ' + ' & '.join(cells) + ' \\\\')
open(f'{OUT}/tab_tuned_rows.tex', 'w').write('\n'.join(rows))

# ------------------------------------------------------------------------------------------- confirmation benchmark
CONFM = ['zeroshot', 'lp_app_t', 'lp_fused_t', 'wise', 'wise_t', 'clip_adapter_t', 'src_mlp_t', 'coral_t', 'dann_t', 'im_t',
         'transclip_zs_t', 'transclip_wise', 'tda_t', 'mt_adv_t', 'xview_t', 'teacher', 'saga', 'saga_kappa', 'oracle']
CN = dict(NAMES); CN.update({m + '_t': NAMES[m] + ' (tuned)' for m in NAMES})
rows = []
best = {}
for col in [('ground>aerial', 'aerial_conf'), ('aerial>ground', 'ground_conf'), ('aerial>ground', 'voc_conf')]:
    vals = {m: agg(REV, col[0], m, [col[1], 'f1_present'])[0] for m in CONFM if m != 'oracle'}
    vals = {m: v for m, v in vals.items() if v == v}
    best[col] = round(100 * max(vals.values()), 1) if vals else None
for m in CONFM:
    cells = []
    for d, cd, base in [('ground>aerial', 'aerial_conf', 'target'), ('aerial>ground', 'ground_conf', 'target3'), ('aerial>ground', 'voc_conf', None)]:
        v = agg(REV, d, m, [cd, 'f1_present']); S[f'{d}|{m}|{cd}|f1p'] = v
        o = agg(REV, d, m, [base, 'f1_present' if base == 'target3' else 'f1']) if base else (np.nan, np.nan, 0)
        S[f'{d}|{m}|{base}|ref_f1'] = o
        S[f'{d}|{m}|{cd}|acc'] = agg(REV, d, m, [cd, 'acc']); S[f'{d}|{m}|{cd}|ece'] = agg(REV, d, m, [cd, 'ece'])
        isb = m != 'oracle' and v[2] and round(100 * v[0], 1) == best[(d, cd)]
        cells += [f(v, bold=isb), f(S[f'{d}|{m}|{cd}|ece'], sd=False)]
        if base:
            cells.append(f(o, sd=False))
    rows.append(f'{CN[m]} & ' + ' & '.join(cells) + ' \\\\')
open(f'{OUT}/tab_confirm_rows.tex', 'w').write('\n'.join(rows))

# ------------------------------------------------------------------------------------------- cluster bootstrap
BOOTM = [('zeroshot', 'Zero-shot CLIP'), ('lp_fused', 'LP-AG (default)'), ('lp_fused_t', 'LP-AG (tuned)'),
         ('wise', 'Zero-shot + LP-A (default)'), ('wise_t', 'Zero-shot + LP-A (tuned)'), ('transclip_zs_t', 'TransCLIP (tuned)'),
         ('tda_t', 'TDA (tuned)'), ('mt_adv_t', 'Mean teacher + adv. (tuned)'), ('xview_t', 'Cross-view contrastive (tuned)'),
         ('teacher', 'SAGA teacher (stage 1)'), ('saga_noadmit', 'SAGA, geometry always admitted'), ('saga_kappa', 'SAGA-$\\kappa$')]


def bstr(k):
    v = BOOT.get(k)
    if v is None:
        return '--'
    if abs(v['mean']) < 1e-12 and abs(v['lo']) < 1e-12 and abs(v['hi']) < 1e-12:
        return 'identical'
    return f"${100 * v['mean']:+.1f}$ [${100 * v['lo']:+.1f}$, ${100 * v['hi']:+.1f}$]"


rows = []
for m, nm in BOOTM:
    cells = []
    for d in DIRS:
        cells += [bstr(f'{d}|target|image|saga-{m}'), bstr(f'{d}|target|sequence|saga-{m}')]
    rows.append(f'{nm} & ' + ' & '.join(cells) + ' \\\\')
open(f'{OUT}/tab_boot_rows.tex', 'w').write('\n'.join(rows))
rows = []
for m, nm in BOOTM:
    cells = []
    for d, cd in [('ground>aerial', 'aerial_conf'), ('aerial>ground', 'ground_conf'), ('aerial>ground', 'voc_conf')]:
        cells.append(bstr(f'{d}|{cd}|{"sequence" if cd != "voc_conf" else "image"}|saga-{m}'))
    rows.append(f'{nm} & ' + ' & '.join(cells) + ' \\\\')
open(f'{OUT}/tab_boot_conf_rows.tex', 'w').write('\n'.join(rows))
S['boot'] = BOOT

# ------------------------------------------------------------------------------------------- admission diagnostics (per seed)
rows = []
for d in DIRS:
    for s in range(5):
        o, im = ADM.get(f'{d}|{s}|object'), ADM.get(f'{d}|{s}|image')
        if o is None:
            continue
        rows.append(' & '.join([('UAV$\\rightarrow$ground' if d == 'aerial>ground' else 'Ground$\\rightarrow$UAV') if s == 0 else '', str(s),
                                f"{100 * o['rho']:.1f}", f"{100 * im['rho']:.1f}", f"{100 * o['pi']:.1f}", f"{100 * o['pseudo_prec_true']:.1f}",
                                f"{100 * o['acc_hat']:.1f} [{100 * o['acc_hat_lo']:.1f}, {100 * o['acc_hat_hi']:.1f}]",
                                f"{100 * im['acc_hat']:.1f}", f"{100 * o['oof_acc_true']:.1f}", f"{100 * o['expert_acc_test']:.1f}",
                                f"{100 * o['floor']:.1f}", f"{im['kappa']['kappa']:.2f} ({im['kappa']['kappa_lo']:.2f})",
                                ('A' if o['admit_floor'] else 'R') + '/' + ('A' if im['admit_kappa'] else 'R')]) + ' \\\\')
    rows.append('\\midrule' if d == 'aerial>ground' else '')
open(f'{OUT}/tab_admission_rows.tex', 'w').write('\n'.join(r for r in rows if r))
for d in DIRS:
    for tag in ('object', 'image', 'noise_object', 'noise_image'):
        for key in ('rho', 'pi', 'acc_hat', 'oof_acc_true', 'pseudo_prec_true', 'expert_acc_test'):
            v = [ADM[f'{d}|{s}|{tag}'][key] for s in range(5) if f'{d}|{s}|{tag}' in ADM]
            if v:
                S[f'adm|{d}|{tag}|{key}'] = (float(np.mean(v)), float(np.std(v, ddof=1)), len(v))
        v = [ADM[f'{d}|{s}|{tag}']['kappa']['kappa'] for s in range(5) if f'{d}|{s}|{tag}' in ADM]
        vl = [ADM[f'{d}|{s}|{tag}']['kappa']['kappa_lo'] for s in range(5) if f'{d}|{s}|{tag}' in ADM]
        if v:
            S[f'adm|{d}|{tag}|kappa'] = (float(np.mean(v)), float(np.std(v, ddof=1)), len(v)); S[f'adm|{d}|{tag}|kappa_lo_min'] = float(min(vl))
            S[f'adm|{d}|{tag}|n_admit_floor'] = int(sum(ADM[f'{d}|{s}|{tag}']['admit_floor'] for s in range(5)))
            S[f'adm|{d}|{tag}|n_admit_kappa'] = int(sum(ADM[f'{d}|{s}|{tag}']['admit_kappa'] for s in range(5)))
    for c in ['person', 'car', 'van', 'truck', 'two-wheeler']:
        for key in ('acc_hat', 'oof_acc_true', 'n'):
            v = [ADM[f'{d}|{s}|object']['per_class'][c][key] for s in range(5) if c in ADM.get(f'{d}|{s}|object', {}).get('per_class', {})]
            if v:
                S[f'adm|{d}|class|{c}|{key}'] = float(np.mean(v))

# ------------------------------------------------------------------------------------------- descriptor ablations
DESC = [('saga', '$[\\mathbf{d};\\mathbf{g}]$ (default)', 'saga_noadmit'), ('saga_nosigma', '$[\\mathbf{d};\\mathbf{g}]$ without $\\sigma$', 'saga_force_nosigma'),
        ('saga_d_g2d', '$\\mathbf{d}$ and 2D box geometry', 'saga_force_d_g2d'), ('saga_donly', '$\\mathbf{d}$ only', 'saga_force_donly'),
        ('saga_gonly', '$\\mathbf{g}$ only', 'saga_force_gonly'), ('saga_g2d', '2D box geometry only', 'saga_force_g2d')]
rows = []
for m, nm, mf in DESC:
    cells = []
    for d in DIRS:
        src = REV
        mm = 'saga_rep' if m == 'saga' else m
        ea = agg(src, d, mm, ['saga', 'expert_acc_target']); ah = agg(src, d, mm, ['saga', 'acc_hat'])
        na = sum(1 for s in range(5) if REV.get(f'{d}|{mm}|{s}', {}).get('saga', {}).get('admitted'))
        f1 = agg(src, d, mm, ['target', 'f1']); f1f = agg(src, d, mf, ['target', 'f1'])
        S[f'desc|{d}|{m}|expert_acc'] = ea; S[f'desc|{d}|{m}|f1'] = f1; S[f'desc|{d}|{m}|f1_forced'] = f1f; S[f'desc|{d}|{m}|n_admit'] = na
        cells += [f(ea, sd=False), f(ah, sd=False), f'{na}/5', f(f1), f(f1f)]
    rows.append(f'{nm} & ' + ' & '.join(cells) + ' \\\\')
open(f'{OUT}/tab_descr_rows.tex', 'w').write('\n'.join(rows))

# ------------------------------------------------------------------------------------------- gates under each degradation
VAR = [('clean', 'clean')] + [(f'rgb:{k}:{s}', f'{n}, {"mild" if s == 0 else "strong"}') for k, n in
                              [('gaussian_noise', 'noise'), ('motion_blur', 'motion blur'), ('low_light', 'low light'), ('fog', 'haze'),
                               ('jpeg', 'JPEG'), ('pixelate', 'pixelation')] for s in (0, 1)] + \
      [(f'dep:{k}:{s}', f'{n}, {"mild" if s == 0 else "strong"}') for k, n in [('depth_noise', 'depth noise'), ('depth_holes', 'depth holes'),
                                                                                ('depth_coarse', 'coarse depth')] for s in (0, 1)] + \
      [(f'coupled:{k}:1', f'{n} (coupled)') for k, n in [('low_light', 'low light'), ('fog', 'haze'), ('motion_blur', 'motion blur')]]
GATES = {'aerial>ground': ['saga', 'saga_noshift', 'saga_uniform', 'saga_entropy'],
         'ground>aerial': ['saga_kappa', 'saga_kappa_noshift', 'saga_kappa_uniform', 'saga_kappa_entropy']}


def rob(d, m, v, key='f1'):
    x = [ROB[f'{d}|{m}|{s}'][v][key] for s in range(5) if f'{d}|{m}|{s}' in ROB and v in ROB[f'{d}|{m}|{s}'] and key in ROB[f'{d}|{m}|{s}'][v]]
    return float(np.mean(x)) if x else np.nan


rows = []
for v, nm in VAR:
    cells = []
    for d in DIRS:
        vals = [rob(d, m, v) for m in GATES[d]]
        bestv = np.nanmax(vals) if not all(np.isnan(vals)) else np.nan
        cells += [('\\textbf{%.1f}' % (100 * x)) if (x == x and round(100 * x, 1) == round(100 * bestv, 1)) else ('%.1f' % (100 * x) if x == x else '--') for x in vals]
    rows.append(f'{nm} & ' + ' & '.join(cells) + ' \\\\')
    if v in ('clean', 'rgb:pixelate:1', 'dep:depth_coarse:1'):
        rows.append('\\midrule')
summ = []
for lab, pref in (('mean, camera', 'rgb:'), ('mean, depth', 'dep:'), ('mean, coupled', 'coupled:')):
    cells = []
    for d in DIRS:
        for m in GATES[d]:
            x = [rob(d, m, v) for v, _ in VAR if v.startswith(pref)]
            S[f'rob|{d}|{m}|{pref}mean'] = float(np.nanmean(x))
            cells.append('%.1f' % (100 * np.nanmean(x)))
    summ.append(f'{lab} & ' + ' & '.join(cells) + ' \\\\')
cells = []
for d in DIRS:
    for m in GATES[d]:
        c0 = rob(d, m, 'clean'); x = [c0 - rob(d, m, v) for v, _ in VAR if v.startswith('dep:')]
        S[f'rob|{d}|{m}|max_depth_drop'] = float(np.nanmax(x)); S[f'rob|{d}|{m}|clean'] = c0
        cells.append('%.1f' % (100 * np.nanmax(x)))
summ.append('largest drop, depth & ' + ' & '.join(cells) + ' \\\\')
open(f'{OUT}/tab_gate_robust_rows.tex', 'w').write('\n'.join(rows + ['\\midrule'] + summ))
for d in DIRS:
    for m in GATES[d] + ['saga', 'teacher', 'saga_noshift', 'saga_noadmit']:
        for v, _ in VAR:
            S[f'rob|{d}|{m}|{v}'] = rob(d, m, v)
            for kd in ('language', 'source', 'target'):
                S[f'rob|{d}|{m}|{v}|w_{kd}'] = rob(d, m, v, 'w_' + kd)

# ------------------------------------------------------------------------------------------- conformal at 95 % (original protocols)
CPM = ['zeroshot', 'wise', 'lp_fused', 'src_mlp', 'coral', 'clip_adapter', 'teacher', 'saga']
CPN = {'zeroshot': 'Zero-shot CLIP', 'wise': 'Zero-shot + LP-A ensemble', 'lp_fused': 'Linear probe, all modalities', 'src_mlp': 'Early fusion, source only',
       'coral': 'Deep CORAL', 'clip_adapter': 'Residual CLIP adapter', 'teacher': 'SAGA teacher (stage 1)', 'saga': 'SAGA (proposed)'}
rows = []
for m in CPM:
    cells = []
    for d in DIRS:
        scp = agg(MAIN, d, m, ['cp', '0.05', 'scp', 'coverage']); sz = agg(MAIN, d, m, ['cp', '0.05', 'scp', 'size'])
        wc = [CPP[f'{d}|{m}|{s}|0.05'] for s in range(5) if f'{d}|{m}|{s}|0.05' in CPP]
        wcov = (float(np.mean([x['coverage'] for x in wc])), 0.0, len(wc)) if wc else (np.nan, np.nan, 0)
        wfull = (float(np.mean([x['full'] for x in wc])), 0.0, len(wc)) if wc else (np.nan, np.nan, 0)
        fs = agg(MAIN, d, m, ['cp', '0.05', 'fewshot_50', 'coverage']); fz = agg(MAIN, d, m, ['cp', '0.05', 'fewshot_50', 'size'])
        fp = agg(MAIN, d, m, ['cp', '0.05', 'fewshot_50', 'coverage_p05'])
        S[f'cp95|{d}|{m}|scp'] = scp; S[f'cp95|{d}|{m}|fs50'] = fs; S[f'cp95|{d}|{m}|fs50_p05'] = fp; S[f'cp95|{d}|{m}|fs50_size'] = fz
        cells += [f(scp), '%.2f' % sz[0], f(wcov, sd=False), f(wfull, sd=False), f(fs), '%.2f' % fz[0]]
    rows.append(f'{CPN[m]} & ' + ' & '.join(cells) + ' \\\\')
open(f'{OUT}/tab_cp95_rows.tex', 'w').write('\n'.join(rows))

# ------------------------------------------------------------------------------------------- exchangeable protocol
EXM = [('zeroshot', 'Zero-shot CLIP'), ('wise', 'Zero-shot + LP-A ensemble'), ('lp_fused', 'Linear probe, all modalities'),
       ('src_mlp', 'Early fusion, source only'), ('transclip_zs', 'TransCLIP'), ('teacher', 'SAGA teacher (stage 1)'),
       ('saga', 'SAGA'), ('saga_kappa', 'SAGA-$\\kappa$')]
rows = []
for alpha in ('0.1', '0.05'):
    rows.append(f'\\multicolumn{{9}}{{l}}{{\\emph{{Nominal coverage {100 * (1 - float(alpha)):.0f}\\%, $k=50$ calibration images}}}} \\\\')
    for m, nm in EXM:
        cells = []
        for d, tag in [('ground>aerial', 'aerial_conf'), ('aerial>ground', 'ground_conf'), ('aerial>ground', 'voc_conf'), ('ground>aerial', 'target')]:
            r = CPX.get(f'exch|{d}|{tag}|{m}|{alpha}|50')
            if r is None:
                cells += ['--', '--']; continue
            S[f'exch|{d}|{tag}|{m}|{alpha}|50'] = r
            cells += [f"{100 * r['cov1']:.1f} ({100 * r['cov1_p05']:.1f})", f"{r['size']:.2f}"]
        rows.append(f'{nm} & ' + ' & '.join(cells) + ' \\\\')
    th = CPX.get(f'exch|ground>aerial|aerial_conf|saga|{alpha}|50')
    if th:
        rows.append(f"Finite-sample theory & \\multicolumn{{8}}{{l}}{{mean {100 * th['theory_mean']:.1f}\\%, 5th percentile {100 * th['theory_p05']:.1f}\\% (Beta distribution of the coverage given the calibration set)}} \\\\")
open(f'{OUT}/tab_cpexch_rows.tex', 'w').write('\n'.join(rows))
for k, v in CPX.items():
    if k.startswith('exch|'):
        S[k] = v

# ------------------------------------------------------------------------------------------- weighted conformal settings
SPN = {'ad_fixed': '$[\\mathbf{a};\\mathbf{d}]$, $C=0.1$ (submitted, fixed)', 'ad_cv': '$[\\mathbf{a};\\mathbf{d}]$, cross-validated $C$',
       'adg_cv': '$[\\mathbf{a};\\mathbf{d};\\mathbf{g}]$, cross-validated $C$ (submitted)', 'pca32_cv': 'PCA-32 of [$\\mathbf{a}$;$\\mathbf{d}$]',
       'pca8_cv': 'PCA-8 of [$\\mathbf{a}$;$\\mathbf{d}$]', 'pca2_cv': 'PCA-2 of [$\\mathbf{a}$;$\\mathbf{d}$]', 'g_cv': 'descriptor $\\mathbf{g}$ (10-d)',
       'post_cv': 'SAGA posterior (5-d)'}
rows = []
for sp, nm in SPN.items():
    cells = []
    for d in DIRS:
        v = [CPX[f'wcp|{d}|saga|{sp}|{s}'] for s in range(5) if f'wcp|{d}|saga|{sp}|{s}' in CPX]
        if not v:
            cells += ['--'] * 5; continue
        mv = {k: float(np.mean([x[k] for x in v])) for k in ('acc', 'ess', 'sat_t', 'coverage', 'full', 'size')}
        S[f'wcp|{d}|{sp}'] = mv
        cells += [f"{100 * mv['acc']:.1f}", f"{100 * mv['ess']:.1f}", f"{100 * mv['sat_t']:.0f}", f"{100 * mv['coverage']:.1f}", f"{100 * mv['full']:.1f}"]
    rows.append(f'{nm} & ' + ' & '.join(cells) + ' \\\\')
open(f'{OUT}/tab_wcp_rows.tex', 'w').write('\n'.join(rows))

# ------------------------------------------------------------------------------------------- detection budgets
rows = []
for d, lab in (('ground>aerial', 'UAV images'), ('aerial>ground', 'Ground images')):
    for K in (30, 100, 300):
        r = DET.get(f'{d}|recall|{K}')
        if r is None:
            continue
        aps = {}
        for m in ('src_mlp', 'wise', 'teacher', 'saga', 'saga_kappa', 'oracle'):
            v = [np.nanmean(DET[f'{d}|{m}|{s}|{K}']['AP50']) for s in range(5) if f'{d}|{m}|{s}|{K}' in DET]
            aps[m] = float(np.mean(v)) if v else np.nan
            S[f'det|{d}|{m}|{K}|map50'] = aps[m]
        yolo4 = float(np.nanmean([x for i, x in enumerate(r['yolo']['AP50']) if i != 2]))
        S[f'det|{d}|recall|{K}'] = r; S[f'det|{d}|yolo4|{K}'] = yolo4
        rows.append(' & '.join([lab if K == 30 else '', str(K), f"{r['props_per_img']:.1f}", f"{100 * r['recall50']:.1f}"] +
                               [f"{100 * r[f'recall50_{b}']:.1f}" if r[f'n_{b}'] > 0 else '--' for b in (10, 16, 32, 64)] +
                               [f"{100 * aps[m]:.1f}" for m in ('src_mlp', 'wise', 'saga', 'saga_kappa', 'oracle')]) + ' \\\\')
    rows.append('\\midrule')
open(f'{OUT}/tab_detbudget_rows.tex', 'w').write('\n'.join(rows[:-1]))

# ------------------------------------------------------------------------------------------- SAGA-kappa and admission summary on all sets
for d in DIRS:
    for m in ('saga', 'saga_kappa', 'teacher', 'saga_noadmit', 'saga_rep', 'saga_imgfold', 'saga_noise', 'saga_kappa_noise'):
        for path in (('target', 'f1'), ('target', 'acc'), ('target', 'ece'), ('tcal', 'f1')):
            S[f'{d}|{m}|{path[0]}|{path[1]}'] = agg(REV, d, m, list(path))
        S[f'{d}|{m}|n_admit'] = sum(1 for s in range(5) if REV.get(f'{d}|{m}|{s}', {}).get('saga', {}).get('admitted'))

# ------------------------------------------------------------------------------------------- descriptor probes
for k, v in load('descr_probe.json').items():
    S[f'probe|{k}'] = v

# ------------------------------------------------------------------------------------------- worst-case shortfall across directions
CANDS = ['zeroshot', 'lp_app', 'lp_app_t', 'lp_fused', 'lp_fused_t', 'wise', 'wise_t', 'clip_adapter', 'clip_adapter_t', 'src_mlp', 'src_mlp_t',
         'dann', 'dann_t', 'coral', 'coral_t', 'pseudo', 'pseudo_t', 'im', 'im_t', 'transclip_zs', 'transclip_zs_t', 'transclip_wise',
         'tda', 'tda_t', 'mt_adv', 'mt_adv_t', 'xview', 'xview_t', 'xplat_src', 'entropy_gate', 'gate_only', 'teacher', 'saga', 'saga_kappa']
EVALS = {'test': [('aerial>ground', 'target', 'f1'), ('ground>aerial', 'target', 'f1')],
         'conf': [('aerial>ground', 'ground_conf', 'f1_present'), ('aerial>ground', 'voc_conf', 'f1_present'), ('ground>aerial', 'aerial_conf', 'f1_present')]}
for ev, cols in EVALS.items():
    table = {m: [agg(REV, d, m, [t, k])[0] for d, t, k in cols] for m in CANDS}
    best = [np.nanmax([table[m][j] for m in CANDS]) for j in range(len(cols))]
    bestm = [max(CANDS, key=lambda m: table[m][j] if table[m][j] == table[m][j] else -1) for j in range(len(cols))]
    for j, (d, t, k) in enumerate(cols):
        S[f'best|{ev}|{d}|{t}'] = best[j]; S[f'bestm|{ev}|{d}|{t}'] = bestm[j]
    for m in CANDS:
        sf = [best[j] - table[m][j] for j in range(len(cols))]
        S[f'shortfall|{ev}|{m}'] = float(np.nanmax(sf))
    others = {m: S[f'shortfall|{ev}|{m}'] for m in CANDS if m not in ('saga', 'saga_kappa', 'teacher')}
    S[f'shortfall_min_other|{ev}'] = float(min(others.values())); S[f'shortfall_min_other_m|{ev}'] = min(others, key=others.get)
    print(ev, 'best', [(bm, round(100 * b, 1)) for bm, b in zip(bestm, best)], 'saga shortfall', round(100 * S[f'shortfall|{ev}|saga'], 2),
          'kappa', round(100 * S[f'shortfall|{ev}|saga_kappa'], 2), 'min other', S[f'shortfall_min_other_m|{ev}'], round(100 * S[f'shortfall_min_other|{ev}'], 2))

# ------------------------------------------------------------------------------------------- reproduction statistics (submitted vs re-executed means)
chg = {}
for k, v in ORIG.items():
    d, m, s = k.split('|')
    chg.setdefault((d, m), []).append((v['target']['f1'], MAIN.get(k, {}).get('target', {}).get('f1', np.nan)))
mx_all, mx_stable = 0.0, 0.0
for (d, m), L in chg.items():
    o = np.mean([a for a, b in L]); n = np.mean([b for a, b in L])
    S[f'repro|{d}|{m}|old'] = o; S[f'repro|{d}|{m}|new'] = n
    mx_all = max(mx_all, abs(n - o))
    if m not in ('dann', 'pseudo'):
        mx_stable = max(mx_stable, abs(n - o))
S['repro_max_change_all'] = mx_all; S['repro_max_change_stable'] = mx_stable

# ------------------------------------------------------------------------------------------- admission-score diagnostics (derived)
for d in DIRS:
    o = [ADM[f'{d}|{s}|object'] for s in range(5) if f'{d}|{s}|object' in ADM]
    im = [ADM[f'{d}|{s}|image'] for s in range(5) if f'{d}|{s}|image' in ADM]
    if not o:
        continue
    S[f'admd|{d}|pi_bias'] = float(np.mean([x['pi'] - x['pseudo_prec_true'] for x in o]))
    S[f'admd|{d}|rho_group_drop'] = float(np.mean([a['rho'] - b['rho'] for a, b in zip(o, im)]))
    S[f'admd|{d}|score_minus_pool'] = float(np.mean([x['acc_hat'] - x['oof_acc_true'] for x in o]))
    S[f'admd|{d}|score_minus_pool_img'] = float(np.mean([x['acc_hat'] - x['oof_acc_true'] for x in im]))
    S[f'admd|{d}|score_minus_test'] = float(np.mean([x['acc_hat'] - x['expert_acc_test'] for x in o]))
    S[f'admd|{d}|score_minus_test_min'] = float(min(x['acc_hat'] - x['expert_acc_test'] for x in o))
    S[f'admd|{d}|score_minus_test_max'] = float(max(x['acc_hat'] - x['expert_acc_test'] for x in o))
    S[f'admd|{d}|score_min'] = float(min(x['acc_hat'] for x in o)); S[f'admd|{d}|score_max'] = float(max(x['acc_hat'] for x in o))
    S[f'admd|{d}|ci_halfwidth'] = float(np.mean([(x['acc_hat_hi'] - x['acc_hat_lo']) / 2 for x in o]))
    S[f'admd|{d}|floor'] = float(np.mean([x['floor'] for x in o]))
    pcb = {}
    for c in ['person', 'car', 'van', 'truck', 'two-wheeler']:
        v = [x['per_class'][c]['acc_hat'] - x['per_class'][c]['oof_acc_true'] for x in o if c in x['per_class']]
        if v:
            pcb[c] = float(np.mean(v)); S[f'admd|{d}|class_bias|{c}'] = pcb[c]
    S[f'admd|{d}|class_bias_maxabs'] = float(max(abs(v) for v in pcb.values()))
    S[f'admd|{d}|class_bias_argmax'] = max(pcb, key=lambda c: abs(pcb[c]))
    k = [x['kappa']['kappa'] for x in im]; kl = [x['kappa']['kappa_lo'] for x in im]
    S[f'admd|{d}|kappa_mean'] = float(np.mean(k)); S[f'admd|{d}|kappa_lo_min'] = float(min(kl))
    nz = [ADM[f'{d}|{s}|noise_image']['kappa'] for s in range(5) if f'{d}|{s}|noise_image' in ADM]
    if nz:
        S[f'admd|{d}|noise_kappa_mean'] = float(np.mean([x['kappa'] for x in nz])); S[f'admd|{d}|noise_kappa_lo_max'] = float(max(x['kappa_lo'] for x in nz))
if 'admd|aerial>ground|score_min' in S and 'admd|ground>aerial|score_max' in S:
    S['admd|score_sep'] = S['admd|aerial>ground|score_min'] - S['admd|ground>aerial|score_max']

# ------------------------------------------------------------------------------------------- gate reliability bins (all sextiles)
GB = load('gate_bins.json')
for d in DIRS:
    if d not in GB:
        continue
    diffs = [r['accS'] - r['accL'] for r in GB[d]]
    for i, v in enumerate(diffs):
        S[f'gbin|{d}|{i}'] = v
    S[f'gbin|{d}|min'] = float(min(diffs)); S[f'gbin|{d}|argmin'] = int(np.argmin(diffs)) + 1
    S[f'gbin|{d}|max'] = float(max(diffs)); S[f'gbin|{d}|argmax'] = int(np.argmax(diffs)) + 1

# ------------------------------------------------------------------------------------------- all methods on the confirmation sets; reversed bootstrap keys
ALLM = sorted(set(k.split('|')[1] for k in REV))
for d, cds in (('aerial>ground', ['ground_conf', 'voc_conf', 'target3']), ('ground>aerial', ['aerial_conf'])):
    for m in ALLM:
        for cd in cds:
            v = agg(REV, d, m, [cd, 'f1_present'])
            if v[2]:
                S[f'{d}|{m}|{cd}|f1p'] = v
        v = agg(REV, d, m, ['target', 'f1'])
        if v[2]:
            S[f'{d}|{m}|target|f1'] = v
BB = dict(BOOT)
for k, v in BOOT.items():
    d, tag, lvl, pair = k.split('|')
    a, b = pair.split('-', 1)
    rk = f'{d}|{tag}|{lvl}|{b}-{a}'
    if rk not in BB:
        BB[rk] = dict(mean=-v['mean'], lo=-v['hi'], hi=-v['lo'], p_le0=1 - v['p_le0'], n_clusters=v['n_clusters'])
S['boot'] = BB

# ------------------------------------------------------------------------------------------- controls, gate ranges, detection summaries
for d in DIRS:
    for m in ('saga_kappa_noise', 'saga_noise'):
        f1s = [REV[f'{d}|{m}|{s}']['target']['f1'] for s in range(5) if f'{d}|{m}|{s}' in REV]
        adm = [REV[f'{d}|{m}|{s}']['saga']['admitted'] for s in range(5) if f'{d}|{m}|{s}' in REV]
        if f1s:
            S[f'ctrl|{d}|{m.replace("saga_", "")}|worst_f1'] = float(min(f1s)); S[f'ctrl|{d}|{m.replace("saga_", "")}|n_admit'] = int(sum(adm))
rng = []
for d in DIRS:
    for pref in ('rgb:', 'coupled:'):
        vals = [S.get(f'rob|{d}|{m}|{pref}mean', np.nan) for m in GATES[d]]
        if not all(np.isnan(vals)):
            S[f'rob|{d}|range|{pref}'] = float(np.nanmax(vals) - np.nanmin(vals)); rng.append(S[f'rob|{d}|range|{pref}'])
if rng:
    S['rob|range_cc_max'] = float(max(rng))
for d in DIRS:
    sp, gaps, ch = [], [], []
    for K in (30, 100, 300):
        v = {m: S.get(f'det|{d}|{m}|{K}|map50', np.nan) for m in ('saga', 'wise', 'oracle', 'src_mlp')}
        if not np.isnan(v['saga']):
            sp.append(max(v['saga'], v['wise'], v['oracle']) - min(v['saga'], v['wise'], v['oracle']))
            gaps.append(v['saga'] - v['src_mlp'])
    if sp:
        S[f'det|{d}|spread_max'] = float(max(sp)); S[f'det|{d}|src_gap_min'] = float(min(gaps))
        S[f'det|{d}|saga_change'] = float(S.get(f'det|{d}|saga|300|map50', np.nan) - S.get(f'det|{d}|saga|30|map50', np.nan))

_hi = [S[f'wcp|{d}|{k}'] for d in DIRS for k in ('pca32_cv', 'pca8_cv')]
_lo = [S[f'wcp|{d}|{k}'] for d in DIRS for k in ('pca2_cv', 'g_cv', 'post_cv')]
S['wcp_hi_acc_min'] = float(min(v['acc'] for v in _hi)); S['wcp_hi_full_min'] = float(min(v['full'] for v in _hi))
S['wcp_lo_acc_min'] = float(min(v['acc'] for v in _lo)); S['wcp_lo_acc_max'] = float(max(v['acc'] for v in _lo))
S['wcp_lo_ess_min'] = float(min(v['ess'] for v in _lo))
_lg = [S[f'wcp|ground>aerial|{k}'] for k in ('pca2_cv', 'g_cv', 'post_cv')]
S['wcp_lo_g2a_cov_min'] = float(min(v['coverage'] for v in _lg)); S['wcp_lo_g2a_cov_max'] = float(max(v['coverage'] for v in _lg))
_ca = [v['covall'] for k, v in S.items() if k.startswith('exch|') and k.endswith('|0.1|50') and isinstance(v, dict)]
S['exch_covall_min'] = float(min(_ca)); S['exch_covall_max'] = float(max(_ca))
S['admd|rho_group_drop_max'] = float(max(abs(S[f'admd|{d}|rho_group_drop']) for d in DIRS))
_tr = ['lp_app_t', 'lp_fused_t', 'clip_adapter_t', 'src_mlp_t', 'dann_t', 'coral_t', 'pseudo_t', 'im_t', 'mt_adv_t', 'xview_t']
S['g2a_tuned_trainable_gap'] = float(100 * (S['ground>aerial|wise_t|test_f1'][0] - max(S[f'ground>aerial|{m}|test_f1'][0] for m in _tr)))
S['repro|pseudo|max_change'] = float(max(abs(S[f'repro|{d}|pseudo|new'] - S[f'repro|{d}|pseudo|old']) for d in DIRS))
json.dump(S, open(f'{OUT}/rev_summary.json', 'w'), indent=0, default=float)
print('tables written; reproduction max abs diff', S['repro_max_abs_diff'], 'over', S['repro_n'])
