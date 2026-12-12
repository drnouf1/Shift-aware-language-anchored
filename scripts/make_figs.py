"""MATLAB-style result figures (PDF + EPS) from the multi-seed result files.
Usage: python -I make_figs.py SUMMARY_JSON MAIN_JSON(S comma) PREDS_NPZ(S comma) EXTRA_JSON FIGDIR"""
import sys, json, os
import numpy as np
sys.path.insert(0, '/home/claude/work/scripts')
import mstyle; mstyle.apply()
import matplotlib.pyplot as plt
import xplat as X

SUM = json.load(open(sys.argv[1]))
R = {}
for f in sys.argv[2].split(','):
    R.update(json.load(open(f)))
P = {}
for f in sys.argv[3].split(','):
    if os.path.exists(f):
        P.update(dict(np.load(f)))
E = json.load(open(sys.argv[4])) if os.path.exists(sys.argv[4]) else {}
FIG = sys.argv[5]
C = mstyle.MATLAB_COLORS
DIRS = ['aerial>ground', 'ground>aerial']
DT = {'aerial>ground': 'UAV → ground', 'ground>aerial': 'Ground → UAV'}
bank = X.Bank()
LBL = {'zeroshot': 'Zero-shot CLIP', 'lp_app': 'LP-A', 'lp_fused': 'LP-AG', 'wise': 'Zero-shot + LP-A',
       'clip_adapter': 'Residual CLIP adapter', 'src_mlp': 'Early fusion (source)', 'dann': 'DANN', 'coral': 'Deep CORAL',
       'pseudo': 'Pseudo-labelling', 'im': 'Info. maximisation', 'xplat_src': 'Two-branch static', 'entropy_gate': 'Entropy-gated fusion',
       'gate_only': 'Two-branch + shift gate', 'saga_deep': 'SAGA deep variant', 'teacher': 'SAGA teacher (stage 1)',
       'saga': 'SAGA (proposed)', 'oracle': 'Target oracle'}


def s(key):
    v = SUM.get(key)
    return (np.nan, np.nan, 0) if v is None else v


# ---------------------------------------------------------------- Fig: main macro-F1 comparison
order = ['zeroshot', 'lp_app', 'lp_fused', 'wise', 'clip_adapter', 'src_mlp', 'xplat_src', 'entropy_gate', 'dann', 'coral',
         'pseudo', 'im', 'saga_deep', 'teacher', 'saga']
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True)
for ax, d in zip(axes, DIRS):
    vals = [s(f'{d}|{m}|target|f1') for m in order]
    y = np.arange(len(order))
    cols = [C[1] if m == 'saga' else (C[4] if m == 'teacher' else (C[0] if m in ('zeroshot', 'lp_app', 'lp_fused', 'wise') else '#8c8c8c')) for m in order]
    ax.barh(y, [v[0] * 100 for v in vals], xerr=[v[1] * 100 for v in vals], color=cols, edgecolor='#262626', lw=0.5,
            height=0.68, error_kw=dict(lw=0.8, capsize=2, ecolor='#262626'))
    orc = s(f'{d}|oracle|target|f1')
    ax.axvline(orc[0] * 100, color=C[3], ls='--', lw=1.1)
    ax.text(orc[0] * 100 + 0.9, (len(order) - 1) / 2, 'target oracle', color=C[3], fontsize=7, ha='left', va='center', rotation=90)
    for yi, v in zip(y, vals):
        ax.text(v[0] * 100 + v[1] * 100 + 0.6, yi, f'{v[0] * 100:.1f}', va='center', fontsize=6.6)
    ax.set_yticks(y); ax.set_yticklabels([LBL[m] for m in order], fontsize=7.4)
    ax.set_xlim(30, 100); ax.set_xlabel('target macro-F1 (%)'); ax.set_title(DT[d]); ax.invert_yaxis(); mstyle.boxed(ax)
fig.tight_layout(w_pad=0.6)
mstyle.save(fig, f'{FIG}/fig_main')

# ---------------------------------------------------------------- Fig: reliability diagrams (seed 0)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
for ax, d in zip(axes, DIRS):
    y = bank.y[bank.idx(d.split('>')[1], 'test')]
    ax.plot([0, 1], [0, 1], color='#7f7f7f', lw=0.9, ls=':')
    for j, m in enumerate(['src_mlp', 'lp_fused', 'wise', 'saga']):
        k = f'{d}|{m}'
        if k not in P:
            continue
        p = np.exp(P[k]); conf = p.max(1); corr = (p.argmax(1) == y).astype(float)
        bins = np.linspace(0, 1, 11); xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mm = (conf > lo) & (conf <= hi)
            if mm.sum() >= 15:
                xs.append(conf[mm].mean()); ys.append(corr[mm].mean())
        ece = s(f'{d}|{m}|target|ece')[0]
        ax.plot(xs, ys, marker=['s', '^', 'D', 'o'][j], color=[C[5], C[2], C[0], C[1]][j], lw=1.3, ms=4,
                label=f'{LBL[m]} (ECE {ece * 100:.1f})')
    ax.set_xlim(0.15, 1.0); ax.set_ylim(0.0, 1.0); ax.set_xlabel('confidence'); ax.set_ylabel('accuracy')
    ax.set_title(DT[d]); ax.legend(loc='upper left', fontsize=6.6); mstyle.boxed(ax)
fig.tight_layout(w_pad=1.0)
mstyle.save(fig, f'{FIG}/fig_calibration')

# ---------------------------------------------------------------- Fig: conformal prediction
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
meths = ['zeroshot', 'wise', 'lp_fused', 'src_mlp', 'coral', 'saga']
ax = axes[0]
w = 0.38
for j, d in enumerate(DIRS):
    cov = [s(f'{d}|{m}|cp|0.1|scp|coverage') for m in meths]
    ax.bar(np.arange(len(meths)) + (j - 0.5) * w, [c[0] for c in cov], yerr=[c[1] for c in cov], width=w,
           color=[C[0], C[1]][j], edgecolor='#262626', lw=0.5, label=DT[d], error_kw=dict(lw=0.7, capsize=1.5))
ax.axhline(0.9, color='k', ls='--', lw=0.9)
ax.set_xticks(range(len(meths))); ax.set_xticklabels([LBL[m].replace(' (proposed)', '') for m in meths], rotation=40, ha='right', fontsize=6.6)
ax.set_ylim(0.3, 1.0); ax.set_ylabel('target coverage'); ax.set_title('(a) Source-calibrated sets', fontsize=9)
ax.legend(fontsize=6.3, loc='lower left'); mstyle.boxed(ax)
ax = axes[1]
_wp = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[1]))), 'cp_post_weights.npz')
if os.path.exists(_wp):
    WZ = np.load(_wp); bins = np.linspace(-3.25, 3.25, 27)
    for j, d in enumerate(DIRS):
        for part, ls_, nm in (('wc', '-', 'source calibration'), ('wt', '--', 'target test')):
            v = np.log10(WZ[f'{d}|{part}'])
            h, _ = np.histogram(v, bins=bins); h = h / h.sum()
            ax.step(bins[:-1], 100 * h, where='post', color=[C[0], C[1]][j], ls=ls_, lw=1.2, label=f'{nm}, {DT[d]}')
ax.set_xlabel('importance weight $\\log_{10} w$'); ax.set_ylabel('objects (%)'); ax.set_xlim(-3.4, 3.4)
ax.set_title('(b) Weighted conformal: weights', fontsize=9); ax.legend(fontsize=5.3, loc='upper center'); mstyle.boxed(ax)
ax = axes[2]
ks = [20, 50, 100, 200]
for j, d in enumerate(DIRS):
    for m, ls_, mk in [('saga', '-', 'o'), ('wise', '--', 's')]:
        cv = [s(f'{d}|{m}|cp|0.1|fewshot_{k}|coverage')[0] for k in ks]
        p5 = [s(f'{d}|{m}|cp|0.1|fewshot_{k}|coverage_p05')[0] for k in ks]
        ax.plot(ks, cv, ls=ls_, marker=mk, color=[C[0], C[1]][j], ms=4, lw=1.2,
                label=f'{LBL[m].replace(" (proposed)", "")}, {DT[d]}')
        ax.plot(ks, p5, ls=':', color=[C[0], C[1]][j], lw=0.8)
ax.axhline(0.9, color='k', ls='--', lw=0.9); ax.set_xscale('log'); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
from matplotlib.ticker import NullFormatter; ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel('labelled target objects $k$'); ax.set_ylabel('target coverage'); ax.set_ylim(0.75, 0.97)
ax.set_title('(c) Few-shot target calibration', fontsize=9); ax.legend(fontsize=5.6, loc='lower right'); mstyle.boxed(ax)
fig.tight_layout(w_pad=0.8)
mstyle.save(fig, f'{FIG}/fig_conformal')

# ---------------------------------------------------------------- Fig: gate behaviour
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
ax = axes[0]
labels = []
xpos = 0
for d in DIRS:
    for part in ('w_source', 'w_target'):
        ws = [R[k]['saga'][part] for k in R if k.startswith(d + '|saga|') and 'saga' in R[k]]
        kinds = [R[k]['saga']['kinds'] for k in R if k.startswith(d + '|saga|') and 'saga' in R[k]]
        W = np.zeros(3)
        for wv, kv in zip(ws, kinds):
            for v, kk in zip(wv, kv):
                W[{'language': 0, 'source': 1, 'target': 2}[kk]] += v / len(ws)
        bottom = 0
        for i, (v, col) in enumerate(zip(W, [C[2], C[0], C[4]])):
            ax.bar(xpos, v, bottom=bottom, color=col, edgecolor='#262626', lw=0.5, width=0.7,
                   label=['language expert', 'source appearance', 'target geometry'][i] if xpos == 0 else None)
            bottom += v
        labels.append(('src' if part == 'w_source' else 'tgt') + '\n' + ('U→G' if d == 'aerial>ground' else 'G→U'))
        xpos += 1
ax.set_xticks(range(xpos)); ax.set_xticklabels(labels, fontsize=7); ax.set_ylim(0, 1.0); ax.set_ylabel('mean gate weight')
ax.set_title('(a) Expert weights', fontsize=9); ax.legend(fontsize=6, loc='lower left'); mstyle.boxed(ax)
ax = axes[1]
_gb = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[1]))), 'gate_bins.json')
GB = json.load(open(_gb)) if os.path.exists(_gb) else {}
for j, d in enumerate(DIRS):
    if d not in GB:
        continue
    xs = [r['s_med'] for r in GB[d]]; ys = [100 * (r['accS'] - r['accL']) for r in GB[d]]
    ax.plot(xs, ys, marker='os'[j], color=[C[0], C[1]][j], lw=1.3, ms=4, label=DT[d])
ax.axhline(0, color='k', lw=0.8, ls='--')
ax.set_xlabel('shift score $s$ (source expert)'); ax.set_ylabel('source $-$ language accuracy (points)')
ax.set_title('(b) Relative reliability vs. shift', fontsize=9); ax.legend(fontsize=6.5, loc='upper right'); mstyle.boxed(ax)
ax = axes[2]
betas = ['0.0', '0.5', '1.0', '2.0', '4.0', '8.0']
ax2 = ax.twinx()
for j, d in enumerate(DIRS):
    v = [s(f'{d}|saga_beta|{b}|f1') for b in betas]
    e = [s(f'{d}|saga_beta|{b}|ece') for b in betas]
    ax.errorbar([float(b) for b in betas], [x[0] * 100 for x in v], yerr=[x[1] * 100 for x in v], marker='os'[j],
                color=[C[0], C[1]][j], lw=1.3, ms=4, capsize=2, label=f'macro-F1, {DT[d]}')
    ax2.plot([float(b) for b in betas], [x[0] * 100 for x in e], marker='os'[j], mfc='white', color=[C[0], C[1]][j], lw=1.0,
             ls='--', ms=3.5, label=f'ECE, {DT[d]}')
ax.set_xscale('symlog', linthresh=0.5); ax.set_xticks([0, 0.5, 1, 2, 4, 8]); ax.set_xticklabels(['0', '0.5', '1', '2', '4', '8'])
ax.set_xlabel('gate sharpness $\\beta$'); ax.set_ylabel('target macro-F1 (%), solid'); ax.set_title('(c) Sensitivity to $\\beta$', fontsize=9)
ax.set_ylim(40, 70); ax2.set_ylim(0, 30); ax2.set_ylabel('target ECE (%), dashed'); ax2.tick_params(direction='in')
from matplotlib.lines import Line2D
hh = [Line2D([], [], color=C[0], marker='o', ms=3.5, lw=1.2), Line2D([], [], color=C[1], marker='s', ms=3.5, lw=1.2),
      Line2D([], [], color='k', lw=1.2), Line2D([], [], color='k', lw=1.0, ls='--')]
ax.legend(hh, ['UAV → ground', 'Ground → UAV', 'macro-F1', 'ECE'], fontsize=5.8, loc='center', ncol=2); mstyle.boxed(ax); ax.tick_params(which='both', right=False)
fig.tight_layout(w_pad=0.8)
mstyle.save(fig, f'{FIG}/fig_gate')

# ---------------------------------------------------------------- Fig: robustness to sensor degradation
if any('|robust|' in k for k in SUM):
    kinds = [('rgb:gaussian_noise', 'noise'), ('rgb:motion_blur', 'motion blur'), ('rgb:low_light', 'low light'), ('rgb:fog', 'haze'),
             ('rgb:jpeg', 'JPEG'), ('rgb:pixelate', 'pixelate'), ('dep:depth_noise', 'depth noise'), ('dep:depth_holes', 'depth holes'),
             ('dep:depth_coarse', 'coarse depth'), ('coupled:low_light', 'low light*'), ('coupled:fog', 'haze*'), ('coupled:motion_blur', 'blur*')]
    meths = [('zeroshot', C[2]), ('wise', C[0]), ('lp_fused', C[5]), ('src_mlp', '#8c8c8c'), ('saga', C[1])]
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 4.6), sharex=True)
    for ax, d in zip(axes, DIRS):
        xs = np.arange(len(kinds)); wbar = 0.16
        for j, (m, col) in enumerate(meths):
            vals = []
            for kk, _ in kinds:
                sev = ['1'] if kk.startswith('coupled') else ['0', '1']
                v = [s(f'{d}|{m}|robust|{kk}:{sv}|f1')[0] for sv in sev]
                vals.append(np.nanmean(v))
            clean = s(f'{d}|{m}|robust|clean|f1')[0]
            ax.bar(xs + (j - 2) * wbar, [100 * v for v in vals], width=wbar, color=col, edgecolor='#262626', lw=0.4,
                   label=f'{LBL[m]} (clean {100 * clean:.1f})')
        ax.set_ylabel('macro-F1 (%)'); ax.set_title(DT[d], fontsize=9); ax.set_ylim(0, 100); ax.set_yticks([0, 20, 40, 60, 80])
        ax.axvline(5.5, color='#7f7f7f', lw=0.8, ls=':'); ax.axvline(8.5, color='#7f7f7f', lw=0.8, ls=':')
        ax.legend(fontsize=6.2, ncol=3, loc='upper center'); mstyle.boxed(ax)
    axes[1].set_xticks(np.arange(len(kinds))); axes[1].set_xticklabels([n for _, n in kinds], rotation=30, ha='right', fontsize=7.5)
    fig.tight_layout(h_pad=0.6)
    mstyle.save(fig, f'{FIG}/fig_robust')

# ---------------------------------------------------------------- Fig: detection
if any('|det|' in k for k in SUM):
    cls = ['person', 'car', 'van', 'truck', 'two-wheeler']
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True)
    for ax, d in zip(axes, DIRS):
        series = [('YOLO11s COCO labels', SUM.get(f'{d}|yolo|AP50'), '#8c8c8c'), ('Early fusion (source)', SUM.get(f'{d}|src_mlp|det|AP50'), C[5]),
                  ('Zero-shot + LP-A', SUM.get(f'{d}|wise|det|AP50'), C[0]), ('SAGA', SUM.get(f'{d}|saga|det|AP50'), C[1])]
        xs = np.arange(5); wbar = 0.2
        for j, (nm, v, col) in enumerate(series):
            if v is None:
                continue
            v = list(v)
            if nm.startswith('YOLO'):
                v[2] = 0.0
            ax.bar(xs + (j - 1.5) * wbar, [100 * (x if x == x else 0) for x in v], width=wbar, color=col, edgecolor='#262626', lw=0.4, label=nm)
        ax.set_xticks(xs); ax.set_xticklabels(cls, fontsize=7.5); ax.set_title(DT[d], fontsize=9)
        mstyle.boxed(ax)
    axes[0].set_ylabel('AP$_{50}$ (%)')
    axes[0].legend(fontsize=6.3, loc='upper right')
    fig.tight_layout(w_pad=0.6)
    mstyle.save(fig, f'{FIG}/fig_detection')
print('figures written')

# ---------------------------------------------------------------- Fig: confusion matrices (seed 0)
cls = ['person', 'car', 'van', 'truck', '2-wheel']
fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.9))
for r, d in enumerate(DIRS):
    y = bank.y[bank.idx(d.split('>')[1], 'test')]
    for c, m in enumerate(['lp_fused', 'wise', 'saga']):
        ax = axes[r, c]; k = f'{d}|{m}'
        if k not in P:
            ax.axis('off'); continue
        pr = P[k].argmax(1)
        cm = np.zeros((5, 5))
        for a_, b_ in zip(y, pr):
            cm[a_, b_] += 1
        cmn = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(cmn, cmap=mstyle.PARULA, vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f'{100 * cmn[i, j]:.0f}', ha='center', va='center', fontsize=6.5,
                        color='white' if cmn[i, j] < 0.55 else 'black')
        ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.grid(False)
        ax.set_xticklabels(cls, rotation=40, ha='right', fontsize=6.5); ax.set_yticklabels(cls if c == 0 else [], fontsize=6.5)
        ax.set_title(f'{LBL[m].replace(" (proposed)", "")}, {DT[d]}', fontsize=7.6)
        if c == 0:
            ax.set_ylabel('true class', fontsize=7.5)
        if r == 1:
            ax.set_xlabel('predicted class', fontsize=7.5)
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02); cb.ax.tick_params(labelsize=7, direction='in')
mstyle.save(fig, f'{FIG}/fig_confusion')
print('confusion written')
