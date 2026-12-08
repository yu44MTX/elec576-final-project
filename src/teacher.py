"""Generate teacher trajectories for corrector training.

For each noise seed, the teacher solves the ODE on the coarse NFE schedule with
every coarse interval split into M equal sub-steps (M x NFE denoiser calls), and
stores the states at all fine points. The corrector is trained to match these
states at the M checkpoints inside each coarse step.

Output: <out_dir>/batch_XXXXX.pt (one per batch) and meta.json.
"""
import argparse
import json
import os
import time

import torch

import config
from common import check_finite, latents_for, load_net, get_schedule
from solvers import fine_schedule, teacher


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=sorted(config.DATASETS))
    p.add_argument('--nfe', type=int, required=True)
    p.add_argument('--solver', default='ipndm', choices=['ipndm', 'euler'])
    p.add_argument('--n_fine', type=int, default=10, help='teacher sub-steps per coarse step (M)')
    p.add_argument('--seeds', type=int, nargs=2, default=list(config.TEACHER_SEEDS), help='[start, stop)')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--out_dir', required=True)
    args = p.parse_args()

    if os.path.exists(os.path.join(args.out_dir, 'meta.json')):
        raise SystemExit(f'{args.out_dir} already holds a finished teacher set; refusing to overwrite')
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda')
    net = load_net(args.dataset, device)
    t_steps = get_schedule(args.nfe, args.dataset, device)
    _, interval_idx = fine_schedule(t_steps, args.n_fine)

    seeds = list(range(*args.seeds))
    t0 = time.time()
    n_batches = 0
    n_split = -(-len(seeds) // args.batch)  # near-equal batches, no tiny last batch
    for b, chunk in enumerate(torch.tensor(seeds).tensor_split(n_split)):
        batch_seeds = chunk.tolist()
        noise, cl = latents_for(batch_seeds, args.dataset, device)
        x_T = noise * t_steps[0]
        x, states = teacher(net, x_T, t_steps, args.solver, args.n_fine, cl, record=True)
        check_finite(x, 'teacher')
        torch.save({
            'seeds': batch_seeds,
            'x_T': x_T.cpu(),
            # interval i -> M + 1 states, from its start to its end
            'intervals': [torch.stack([states[j] for j in idx]) for idx in interval_idx],
            'class_labels': cl.cpu() if cl is not None else None,
        }, os.path.join(args.out_dir, f'batch_{b:05d}.pt'))
        n_batches += 1
        if b % 10 == 0:
            print(f'batch {b}: {len(batch_seeds)} seeds, {time.time() - t0:.0f}s', flush=True)

    meta = dict(dataset=args.dataset, nfe=args.nfe, solver=args.solver, n_fine=args.n_fine,
                seeds=args.seeds, batch=args.batch, n_batches=n_batches,
                t_steps=t_steps.cpu().tolist(), seconds=round(time.time() - t0, 1),
                gpu=torch.cuda.get_device_name())
    with open(os.path.join(args.out_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta))


if __name__ == '__main__':
    main()
