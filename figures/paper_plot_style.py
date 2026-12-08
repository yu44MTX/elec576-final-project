"""Shared matplotlib style for the report and poster figures."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, 'results')
FIG_DIR = os.path.join(REPO, 'figures')
NFES = [5, 6, 8, 10]

matplotlib.rcParams.update({
    'font.size': 9, 'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7.5,
    'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'axes.spines.top': False, 'axes.spines.right': False,
    'mathtext.fontset': 'stix', 'pdf.fonttype': 42,
})
# Colorblind-safe (Okabe-Ito); one fixed color per method across all figures.
C = {'euler': '#000000', 'ipndm': '#E69F00', 'dpmpp2m': '#56B4E9', 'ours': '#D55E00',
     'pas': '#009E73', 'gits': '#0072B2', 'amed': '#CC79A7', 'teacher': '#999999'}


def load(path):
    with open(os.path.join(RES, path)) as f:
        return json.load(f)


def fid(name):
    """FID of results/fid/<name>.json, or None if that run has not finished."""
    p = os.path.join(RES, 'fid', name + '.json')
    return load(os.path.join('fid', name + '.json'))['fid'] if os.path.exists(p) else None


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'{name}.{ext}'))
    print('saved', name)
