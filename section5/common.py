"""Shared settings: output folders, plot style, logging of quoted numbers."""
import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'output')
FIG = os.path.join(OUT, 'figures')
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
    'grid.color': '#e6e5e0', 'grid.linewidth': 0.6, 'lines.linewidth': 1.4,
    'legend.frameon': False, 'savefig.dpi': 200, 'axes.titlesize': 9,
    'axes.titlelocation': 'left'})

BLUE, ORANGE, AQUA, PURPLE, INK, MUTED = '#2a78d6', '#eb6834', '#1baf7a', '#8a4fd1', '#0b0b0b', '#8a8984'
NCOL = {0: BLUE, 1: '#7fb2ea', 2: ORANGE, 3: '#f3a37f', 4: AQUA, 5: '#86d6b9', 6: PURPLE, 8: '#c2185b'}
NLS = {0: (0, (4, 2)), 2: '-', 4: (0, (1, 1.2)), 6: '-.', 1: ':', 3: ':', 5: ':', 8: '-'}


def savefig(fig, name):
    fig.savefig(os.path.join(FIG, name + '.pdf'))
    fig.savefig(os.path.join(FIG, name + '.png'))


class Tee:
    """Write everything printed to the console also to output/<name>.log."""

    def __init__(self, name):
        self.f = open(os.path.join(OUT, name + '.log'), 'w')
        self.stdout = sys.stdout
        sys.stdout = self

    def write(self, s):
        self.stdout.write(s)
        self.f.write(s)

    def flush(self):
        self.stdout.flush()
        self.f.flush()
