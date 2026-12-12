"""MATLAB-like figure styling for matplotlib (Helvetica-metric font, boxed axes, inward ticks on all sides,
MATLAB default colour order, light grid, parula colormap) and dual PDF + EPS export."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

MATLAB_COLORS = ['#0072BD', '#D95319', '#EDB120', '#7E2F8E', '#77AC30', '#4DBEEE', '#A2142F']

# parula approximation (anchor points sampled along MATLAB's default colormap)
_PARULA = [(0.2081, 0.1663, 0.5292), (0.2116, 0.2611, 0.7758), (0.0779, 0.3897, 0.8670), (0.0429, 0.4963, 0.8429),
           (0.0590, 0.5876, 0.7893), (0.0590, 0.6656, 0.7151), (0.1802, 0.7253, 0.6037), (0.3943, 0.7614, 0.4497),
           (0.6206, 0.7623, 0.2853), (0.8259, 0.7392, 0.1938), (0.9741, 0.7563, 0.2370), (0.9629, 0.8798, 0.1515),
           (0.9763, 0.9831, 0.0538)]
PARULA = LinearSegmentedColormap.from_list('parula', _PARULA, N=256)


def apply():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 9, 'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.labelsize': 9.5,
        'axes.linewidth': 0.6, 'axes.edgecolor': '#262626', 'axes.labelcolor': '#262626',
        'axes.prop_cycle': matplotlib.cycler(color=MATLAB_COLORS), 'axes.grid': True,
        'grid.color': '#dedede', 'grid.linestyle': '-', 'grid.linewidth': 0.5, 'grid.alpha': 1.0,
        'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
        'xtick.major.size': 3.5, 'ytick.major.size': 3.5, 'xtick.minor.size': 2, 'ytick.minor.size': 2,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.color': '#262626', 'ytick.color': '#262626',
        'legend.frameon': True, 'legend.edgecolor': '#262626', 'legend.fancybox': False, 'legend.framealpha': 1.0,
        'legend.fontsize': 8, 'lines.linewidth': 1.5, 'lines.markersize': 5,
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'savefig.dpi': 300, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.axisbelow': True,
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic',
        'mathtext.bf': 'Liberation Sans:bold'})


def boxed(ax):
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.6)
    ax.tick_params(which='both', direction='in', top=True, right=True)
    return ax


def save(fig, path_noext):
    fig.savefig(path_noext + '.pdf', bbox_inches='tight')
    fig.savefig(path_noext + '.eps', bbox_inches='tight')
    fig.savefig(path_noext + '.png', bbox_inches='tight', dpi=150)
    plt.close(fig)
