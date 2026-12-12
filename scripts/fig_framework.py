"""Schematic of SAGA (shift-aware gating with language anchors and cross-modal admission), MATLAB-like style."""
import sys
sys.path.insert(0, '/home/claude/work/scripts')
import mstyle; mstyle.apply()
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = sys.argv[1]
fig, ax = plt.subplots(figsize=(7.4, 4.1))
ax.set_xlim(0, 100); ax.set_ylim(3, 60); ax.axis('off')
C = mstyle.MATLAB_COLORS
L = {'blue': '#dbe9f6', 'orange': '#f9e0d3', 'yellow': '#fbf0d0', 'purple': '#eadcef', 'green': '#e3efd3',
     'cyan': '#dcf1fa', 'grey': '#efefef'}


def box(x, y, w, h, text, fc, ec, fs=6.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.2,rounding_size=0.8', fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color='#1a1a1a', linespacing=1.25)
    return (x, y, w, h)


def arrow(p, q, c='#404040', ls='-', lw=0.9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0))


def line(p, q, c='#404040', ls='-', lw=0.9):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=c, ls=ls, lw=lw, solid_capstyle='butt')


def head(x, text, color):
    ax.text(x, 57.0, text, ha='center', fontsize=7.0, weight='bold', color=color)


# ---------------------------------------------------------------- column 1: platforms and objects
ax.add_patch(FancyBboxPatch((0.0, 31.6), 13.6, 23.0, boxstyle='round,pad=0.2,rounding_size=0.8', fc='white',
                            ec='#909090', lw=0.7, ls='--'))
box(0.8, 45.0, 12.0, 8.2, 'Source platform\n(labelled objects)', L['blue'], C[0])
box(0.8, 33.0, 12.0, 8.2, 'Target platform\n(unlabelled\nobjects)', L['orange'], C[1])
ax.add_patch(FancyArrowPatch((6.8, 44.8), (6.8, 41.4), arrowstyle='<|-|>', mutation_scale=6, color=C[3], lw=0.9,
                             ls='--', shrinkA=0, shrinkB=0))
ax.text(7.5, 43.1, 'transfer', fontsize=5.5, color=C[3], va='center')
box(0.5, 16.5, 12.6, 10.0, 'Object boxes\n(annotations or\nfrozen YOLO11\nproposals)', L['grey'], '#606060')
arrow((6.8, 31.4), (6.8, 26.7))
head(6.8, 'Platforms', '#404040')

# ---------------------------------------------------------------- column 2: frozen foundation models
ea = box(16.5, 47.0, 15.5, 7.0, 'RGB crop → CLIP\nimage encoder: $\\mathbf{a}$', L['cyan'], C[5])
ed = box(16.5, 37.5, 15.5, 7.0, 'MiDaS depth crop →\nCLIP encoder: $\\mathbf{d}$', L['cyan'], C[5])
eg = box(16.5, 28.0, 15.5, 7.0, 'Viewpoint-normalised\ngeometry: $\\mathbf{g}$', L['cyan'], C[5])
et = box(16.5, 12.0, 15.5, 7.0, 'Class prompts →\nCLIP text encoder: $\\mathbf{t}_c$', L['cyan'], C[5])
head(24.25, 'Frozen foundation models', '#1f7fa8')
for (x, y, w, h) in (ea, ed, eg):
    arrow((13.3, 21.5), (16.3, y + h / 2))

# ---------------------------------------------------------------- column 3: modality experts
xl = box(36.0, 46.0, 17.0, 8.5, 'Language expert\n$100\\,\\langle\\mathbf{a},\\mathbf{t}_c\\rangle$, never fitted', L['purple'], C[3])
xs = box(36.0, 35.5, 17.0, 8.5, 'Source appearance\nexpert: linear on $\\mathbf{a}$\n(source labels)', L['purple'], C[3])
xt = box(36.0, 25.0, 17.0, 8.5, 'Target geometric\nexpert: linear on $[\\mathbf{d};\\mathbf{g}]$\n(target pseudo-labels)', L['purple'], C[3])
head(44.5, 'Modality experts', C[3])
arrow((32.2, 50.8), (35.8, 50.8)); arrow((32.2, 50.0), (35.8, 40.6))
arrow((32.2, 41.0), (35.8, 30.4)); arrow((32.2, 31.5), (35.8, 28.4))
# language anchors feed the language expert (dashed route)
line((32.2, 15.5), (34.3, 15.5), c=C[3], ls='--'); line((34.3, 15.5), (34.3, 48.3), c=C[3], ls='--')
arrow((34.3, 48.3), (35.8, 48.3), c=C[3], ls='--')

# ---------------------------------------------------------------- column 4: label-free adaptation stages
s1 = box(57.0, 46.0, 18.0, 8.5, 'Stage 1: teacher\ngated product of\nlanguage and source\nexperts', L['green'], C[4], fs=6.1)
s2 = box(57.0, 34.5, 18.0, 9.5, 'Stage 2: cross-modal transfer;\npseudo-labels filtered by\nconfidence quantile within\neach predicted class', L['green'], C[4], fs=5.7)
s3 = box(57.0, 21.0, 18.0, 11.0, 'Stage 3: admission\nheuristic score\n$\\widehat{acc}_G=\\rho\\pi+(1-\\rho)\\,\\frac{1-\\pi}{C-1}$\nsubmitted: > language floor\nrevised: $\\kappa_{\\mathrm{lo}}>0$', L['green'], C[4], fs=5.4)
head(66.0, 'Label-free adaptation', '#4f7a1f')
arrow((53.4, 50.2), (56.8, 50.2)); arrow((53.4, 39.7), (56.8, 47.6))
arrow((66.0, 45.8), (66.0, 44.2))
arrow((56.8, 37.0), (53.4, 31.0), c=C[4])
ax.text(55.3, 35.4, 'fit', fontsize=5.6, color='#4f7a1f', ha='center')
arrow((53.4, 27.4), (56.8, 26.8), c=C[4])
ax.text(55.1, 25.6, '$\\rho$', fontsize=6.0, color='#4f7a1f', ha='center', va='top')
ax.text(66.0, 18.8, '$\\rho$: cross-validated agreement of the\ngeometric expert with the pseudo-labels\n'
        '$\\pi$: calibrated teacher precision', ha='center', va='top', fontsize=5.3, color='#4f7a1f', linespacing=1.3)

# ---------------------------------------------------------------- column 5: deployment
d1 = box(79.0, 46.0, 20.5, 8.5, 'Per-object shift score\n$s_e=\\log$ Mahalanobis distance\nrelative to own data', L['yellow'], C[2])
d2 = box(79.0, 34.5, 20.5, 9.5, 'Shift-aware gate\n$w_e\\propto\\widehat{acc}_e\\,\\exp(-\\beta\\,[s_e]_+)$\nlog-linear pooling', L['yellow'], C[2])
d3 = box(79.0, 23.5, 20.5, 8.5, 'Temperature scaling;\nsplit, weighted or few-shot\nconformal prediction sets', L['yellow'], C[2])
d4 = box(79.0, 12.0, 20.5, 8.5, 'Class, calibrated confidence,\nprediction set, detection score', L['grey'], '#606060')
head(89.25, 'Deployment on the target', '#9c7a00')
arrow((75.2, 50.2), (78.8, 50.2))
arrow((75.2, 26.5), (78.8, 37.0), c=C[4])
ax.text(76.7, 26.3, 'admit/\nreject', fontsize=5.1, color='#4f7a1f', ha='center', va='top')
arrow((89.25, 45.8), (89.25, 44.2)); arrow((89.25, 34.3), (89.25, 32.2)); arrow((89.25, 23.3), (89.25, 20.7))
ax.text(50, 5.0, 'Bidirectional, offline object-level protocol on unpaired datasets (UAV → ground, ground → UAV). Experts are fitted with source\n'
        'labels and unlabelled target objects only; labelled target objects served development, few-shot calibration and evaluation.', ha='center', fontsize=6.3, color='#333333')
mstyle.save(fig, OUT)
print('saved', OUT)
