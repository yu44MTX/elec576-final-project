"""LaTeX tables for the report, read from results/. Missing runs print as \\tbd{}.

Writes figures/table_main.tex and figures/table_ablation.tex.
"""
import json
import os

from paper_plot_style import FIG_DIR, NFES, RES, fid, load


def num(v, bold=False):
    if v is None:
        return r'\tbd{}'
    s = f'{v:.2f}'
    return rf'\textbf{{{s}}}' if bold else s


def row(label, vals, best=None):
    """vals: numbers, None (not run yet) or ready-made strings such as '--'."""
    cells = []
    for i, v in enumerate(vals):
        if isinstance(v, str):
            cells.append(v)
        else:
            cells.append(num(v, bold=(best is not None and best[i] is not None and v is not None and abs(v - best[i]) < 1e-9)))
    return f'{label} & ' + ' & '.join(cells) + r' \\'


def best_dpm(n):
    v = [x for x in (fid(f'cifar10_dpmpp2m_nfe{n}'), fid(f'cifar10_dpmpp2m_lof_nfe{n}')) if x is not None]
    return min(v) if v else None


def train_hours(name):
    p = os.path.join(RES, 'train', name + '.json')
    return load(os.path.join('train', name + '.json'))['train_seconds'] / 3600 if os.path.exists(p) else None


def main():
    pub = load('published_baselines.json')
    c = pub['cifar10']
    def ours(n_sub):  # '--' where a run has no result
        return [fid(f'cifar10_nfe{n}_both_n{n_sub}_s0') or '--' for n in NFES]
    ours50, ours1 = ours(50), ours(1)
    rows_run = [('Euler (DDIM)', [fid(f'cifar10_euler_nfe{n}') for n in NFES]),
                ('iPNDM', [fid(f'cifar10_ipndm_nfe{n}') for n in NFES]),
                ('DPM-Solver++(2M)', [best_dpm(n) for n in NFES])]
    best = []
    for i in range(len(NFES)):
        col = [vals[i] for _, vals in rows_run] + [ours50[i], ours1[i]]
        col = [v for v in col if isinstance(v, float)]
        best.append(min(col) if col else None)
    teacher = [fid('cifar10_teacher_ipndm_nfe5'), '--', '--', fid('cifar10_teacher_ipndm_nfe10')]  # 6, 8 not run by design
    lines = [r'\begin{tabular}{@{}lcccc@{}}', r'\toprule',
             r'Method & NFE 5 & 6 & 8 & 10 \\', r'\midrule',
             r'\multicolumn{5}{@{}l}{\emph{Training-free, run by us}} \\']
    lines += [row(lab, vals, best) for lab, vals in rows_run]
    lines += [row(r'Teacher (iPNDM, $10\times$NFE)', teacher)]
    lines += [r'\multicolumn{5}{@{}l}{\emph{Euler + ours, run by us}} \\',
              row(r'$n=50$ micro-steps', ours50[:3] + ['--'], best),
              row(r'$n=1$ (one correction per step)', ours1, best),
              r'\midrule',
              r'\multicolumn{5}{@{}l}{\emph{Published, learned or searched, DDIM base}} \\']
    for key, lab in (('DDIM + PAS', 'DDIM + PAS~\\cite{wang2025pas}'), ('DDIM + GITS', 'DDIM + GITS~\\cite{chen2024gits}'),
                     ('AMED-Plugin on DDIM', 'DDIM + AMED$^\\dagger$~\\cite{zhou2024amed}')):
        lines.append(row(lab, c[key]['fid']))
    lines.append(r'\multicolumn{5}{@{}l}{\emph{Published, stronger base solver}} \\')
    for key, lab in (('iPNDM + PAS', 'iPNDM + PAS~\\cite{wang2025pas}'), ('iPNDM + GITS', 'iPNDM + GITS~\\cite{chen2024gits}'),
                     ('AMED-Plugin on iPNDM', 'iPNDM + AMED$^\\dagger$~\\cite{zhou2024amed}'),
                     ('DPM-Solver-v3', 'DPM-Solver-v3$^\\ddagger$~\\cite{zheng2023dpmv3}')):
        lines.append(row(lab, c[key]['fid']))
    lines += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(FIG_DIR, 'table_main.tex'), 'w').write('\n'.join(lines) + '\n')

    abl = [('Euler, no correction', 'cifar10_euler_nfe5', None),
           ('Global block only, $n=50$', 'cifar10_nfe5_global_n50_s0', 'cifar10_nfe5_global_n50_s0'),
           ('Local block only, $n=50$', 'cifar10_nfe5_local_n50_s0', 'cifar10_nfe5_local_n50_s0'),
           ('Both blocks, $n=50$, seed 0', 'cifar10_nfe5_both_n50_s0', 'cifar10_nfe5_both_n50_s0'),
           ('Both blocks, $n=50$, seed 1', 'cifar10_nfe5_both_n50_s1', 'cifar10_nfe5_both_n50_s1'),
           ('Both blocks, $n=10$', 'cifar10_nfe5_both_n10_s0', 'cifar10_nfe5_both_n10_s0'),
           ('Both blocks, $n=1$, seed 0', 'cifar10_nfe5_both_n1_s0', 'cifar10_nfe5_both_n1_s0'),
           ('Both blocks, $n=1$, seed 1', 'cifar10_nfe5_both_n1_s1', 'cifar10_nfe5_both_n1_s1'),
           ('Both, $n=50$, Euler teacher', 'cifar10_nfe5_both_n50_s0_eulerteacher', 'cifar10_nfe5_both_n50_s0_eulerteacher')]
    lines = [r'\begin{tabular}{@{}lcc@{}}', r'\toprule',
             r'Variant (NFE 5) & FID & Train (h) \\', r'\midrule']
    for lab, fname, run in abl:
        h = train_hours(run) if run else None
        hs = '--' if run is None else (r'\tbd{}' if h is None else f'{h:.1f}')
        lines.append(f'{lab} & {num(fid(fname))} & {hs}' + r' \\')
    lines.append(f'Teacher, 50 NFE & {num(fid("cifar10_teacher_ipndm_nfe5"))} & --' + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(FIG_DIR, 'table_ablation.tex'), 'w').write('\n'.join(lines) + '\n')

    print('tables written')


if __name__ == '__main__':
    main()
