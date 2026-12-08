"""Error of one Euler step from the teacher state, against the noise level at the start of the step.

(a) share of the error energy inside the k-dim trajectory subspace (mean over samples);
(b) RMS of the error, i.e. how much error each step makes;
(c) share of the energy above 0.25 cycles/pixel for the in-subspace part and the residual.
n = 1000 samples per NFE, CIFAR-10.
"""
import numpy as np
from matplotlib.ticker import NullFormatter

from paper_plot_style import C, load, plt, save


def main():
    runs = {n: load(f'analysis/error_cifar10_nfe{n}.json') for n in (5, 10)}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.05))
    style = {5: dict(ls='-', marker='o'), 10: dict(ls='--', marker='s')}
    for n, d in runs.items():
        sig = np.array(d['t_steps'][:-1])
        st = dict(ms=3, lw=1.2, **style[n])
        ax = axes[0]
        ax.plot(sig, d['subspace_energy_share']['4'], color=C['ours'], label='k = 4' if n == 5 else None, **st)
        ax.plot(sig, d['subspace_energy_share']['1'], color=C['teacher'], label='k = 1' if n == 5 else None, **st)
        axes[1].plot(sig, d['error_rms_per_step'], color=C['euler'], label=f'NFE {n} ' + ('(solid)' if n == 5 else '(dashed)'), **st)
        hf = d['high_freq_energy_fraction']
        axes[2].plot(sig, hf['subspace'], color=C['gits'], label='in subspace' if n == 5 else None, **st)
        axes[2].plot(sig, hf['residual'], color=C['ipndm'], label='residual' if n == 5 else None, **st)
    labels = ['Error energy in subspace', 'RMS error of one step', 'Energy above 0.25 cyc/px']
    for ax, lab in zip(axes, labels):
        ax.set_xscale('log')
        ax.invert_xaxis()
        ax.set_xlabel(r'noise level $\sigma_i$ at step start')
        ax.set_ylabel(lab)
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylim(0, 1)
    axes[2].set_ylim(0, 1)
    axes[0].legend(frameon=False, fontsize=7, loc='upper right')
    axes[1].legend(frameon=False, fontsize=7)
    axes[2].legend(frameon=False, fontsize=7, loc='upper left')
    for ax, t in zip(axes, '(a) (b) (c)'.split()):
        ax.text(0.02, 1.02, t, transform=ax.transAxes, fontsize=8, va='bottom')
    fig.tight_layout(w_pad=1.2)
    save(fig, 'fig_error_cifar10')
    for n, d in runs.items():
        z = np.load(f"{__import__('paper_plot_style').RES}/analysis/error_cifar10_nfe{n}.npz")
        tot, sub = z['total_sum'].sum(1), z['subspace_sum'].sum(1)
        print(f'NFE {n}: energy-weighted share over all steps, k = 4: {sub.sum() / tot.sum():.3f}')



def poster():
    """Two-panel version for the poster: (a) and (c) only."""
    runs = {n: load(f'analysis/error_cifar10_nfe{n}.json') for n in (5, 10)}
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.0))
    style = {5: dict(ls='-', marker='o'), 10: dict(ls='--', marker='s')}
    for n, d in runs.items():
        sig = np.array(d['t_steps'][:-1])
        st = dict(ms=3, lw=1.2, **style[n])
        axes[0].plot(sig, d['subspace_energy_share']['4'], color=C['ours'], label=f'NFE {n}', **st)
        hf = d['high_freq_energy_fraction']
        axes[1].plot(sig, hf['subspace'], color=C['gits'], label='in subspace' if n == 5 else None, **st)
        axes[1].plot(sig, hf['residual'], color=C['ipndm'], label='residual' if n == 5 else None, **st)
    for ax, lab in zip(axes, ['Error share in subspace', 'High-frequency share']):
        ax.set_xscale('log')
        ax.invert_xaxis()
        ax.set_xlabel(r'noise level $\sigma$ at step start')
        ax.set_ylabel(lab)
        ax.set_ylim(0, 1)
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0].legend(frameon=False, fontsize=7, loc='lower right')
    axes[1].legend(frameon=False, fontsize=7, loc='upper left')
    fig.tight_layout(w_pad=1.0)
    save(fig, 'fig_error_poster')


if __name__ == '__main__':
    main()
    poster()
