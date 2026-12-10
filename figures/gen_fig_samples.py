"""Uncurated samples at NFE 5 from the same noise seeds (first 16 FID seeds), cropped from the FID grids."""
import os

import matplotlib.image as mpimg

from paper_plot_style import C, RES, fid, plt, save

PANELS = [('cifar10_euler_nfe5', 'Euler, 5 NFE'), ('cifar10_ipndm_nfe5', 'iPNDM, 5 NFE'),
          ('cifar10_nfe5_both_n50_s0', 'Euler + ours, 5 NFE'), ('cifar10_teacher_ipndm_nfe5', 'Teacher, 50 NFE')]


def crop(path, rows=4, cols=4, size=32, pad=1):
    g = mpimg.imread(path)
    return g[pad:pad + rows * (size + pad) - pad, pad:pad + cols * (size + pad) - pad]


def main():
    have = [(n, t) for n, t in PANELS if os.path.exists(os.path.join(RES, 'fid', n + '_grid.png'))]
    fig, axes = plt.subplots(1, len(have), figsize=(1.75 * len(have), 1.95))
    for ax, (name, title) in zip(axes, have):
        ax.imshow(crop(os.path.join(RES, 'fid', name + '_grid.png')), interpolation='nearest')
        ax.set_title(title, fontsize=8)
        ax.axis('off')
    save(fig, 'fig_samples_cifar10')



def poster():
    """2 x 2 version for the narrow poster column."""
    fig, axes = plt.subplots(2, 2, figsize=(3.3, 3.55))
    for ax, (name, title) in zip(axes.flat, PANELS):
        ax.imshow(crop(os.path.join(RES, 'fid', name + '_grid.png')), interpolation='nearest')
        ax.set_title(title, fontsize=9)
        ax.axis('off')
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.4)
    save(fig, 'fig_samples_poster')


def qual():
    """2 x 2 grid for the report's qualitative figure, with each sampler's FID-50k in the title."""
    fig, axes = plt.subplots(2, 2, figsize=(3.0, 3.25))
    for ax, (name, title) in zip(axes.flat, PANELS):
        ax.imshow(crop(os.path.join(RES, 'fid', name + '_grid.png')), interpolation='nearest')
        v = fid(name)
        ours = 'ours' in title
        ax.set_title(f'{title}\nFID {v:.2f}', fontsize=8, color=C['ours'] if ours else 'black',
                     fontweight='bold' if ours else 'normal', linespacing=1.1)
        ax.axis('off')
    fig.tight_layout(pad=0.2, h_pad=1.1, w_pad=0.35)
    save(fig, 'fig_samples_2x2')


if __name__ == '__main__':
    main()
    poster()
    qual()
