"""FID-50k vs NFE on CIFAR-10: measured samplers (filled, solid) and published DDIM-based learned methods (open, dashed)."""
from matplotlib.ticker import NullFormatter, ScalarFormatter

from paper_plot_style import C, NFES, fid, load, plt, save


def best_dpmpp(ds, nfe):
    vals = [v for v in (fid(f'{ds}_dpmpp2m_nfe{nfe}'), fid(f'{ds}_dpmpp2m_lof_nfe{nfe}')) if v is not None]
    return min(vals) if vals else None


def series(f):
    pts = [(n, f(n)) for n in NFES]
    return [p for p in pts if p[1] is not None]


def main(ds='cifar10'):
    pub = load('published_baselines.json')[ds]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    measured = [
        ('Euler (DDIM)', C['euler'], 'o', lambda n: fid(f'{ds}_euler_nfe{n}')),
        ('iPNDM', C['ipndm'], 's', lambda n: fid(f'{ds}_ipndm_nfe{n}')),
        ('DPM-Solver++(2M)', C['dpmpp2m'], '^', lambda n: best_dpmpp(ds, n)),
        ('Euler + ours, n = 1', C['ours'], 'D', lambda n: fid(f'{ds}_nfe{n}_both_n1_s0')),
        ('Euler + ours, n = 50', '#F4A582', 'd', lambda n: fid(f'{ds}_nfe{n}_both_n50_s0')),
    ]
    for label, color, m, f in measured:
        pts = series(f)
        if pts:
            ax.plot(*zip(*pts), color=color, marker=m, ms=4, lw=1.4, label=label)
    for key, label, color in (('DDIM + PAS', 'DDIM + PAS [pub.]', C['pas']),
                              ('DDIM + GITS', 'DDIM + GITS [pub.]', C['gits']),
                              ('AMED-Plugin on DDIM', 'DDIM + AMED [pub.]', C['amed'])):
        pts = [(n, v) for n, v in zip(NFES, pub[key]['fid']) if v is not None]
        ax.plot(*zip(*pts), color=color, marker='o', ms=4, mfc='white', lw=0.9, ls='--', label=label)
    ax.set_yscale('log')
    ax.set_yticks([2, 3, 5, 10, 20, 50])
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(NFES)
    ax.set_xlabel('NFE (denoiser calls)')
    ax.set_ylabel('FID-50k (lower is better)')
    ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.22), columnspacing=1.0)
    save(fig, f'fig_fid_nfe_{ds}')


if __name__ == '__main__':
    main()
