"""Train the in-step corrector on teacher trajectories.

The student runs one coarse step at a time from the
teacher's x_T; inside step i the corrector output is compared with the teacher
states at the M checkpoints of that step (L2 + lambda * LPIPS); the loss of each
step is backpropagated on its own and the state is detached before the next step;
one optimizer step per batch. The checkpoint with the lowest epoch loss is kept.
"""
import argparse
import glob
import json
import math
import os
import time

import lpips
import torch

import config
from common import check_finite, direction, load_net, set_seed
import subspace
from corrector import InStepCorrector


def load_teacher(teacher_dir):
    with open(os.path.join(teacher_dir, 'meta.json')) as f:
        meta = json.load(f)
    files = sorted(glob.glob(os.path.join(teacher_dir, 'batch_*.pt')))
    if len(files) != meta['n_batches']:
        raise RuntimeError(f"{teacher_dir}: {len(files)} batch files, meta says {meta['n_batches']}")
    batches = [torch.load(f, map_location='cpu', weights_only=False) for f in files]
    return meta, batches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher_dir', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--mode', default='both', choices=['both', 'global', 'local'])
    p.add_argument('--n_sub', type=int, default=50, help='micro-steps per coarse step')
    p.add_argument('--k', type=int, default=4, help='subspace dimension of the global block')
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--mid', type=int, default=32)
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--lambda_lpips', type=float, default=0.1)
    p.add_argument('--early_stop', type=int, default=15)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    if os.path.exists(os.path.join(args.out_dir, 'summary.json')):
        raise SystemExit(f'{args.out_dir} already holds a finished run; refusing to overwrite')
    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device('cuda')

    meta, batches = load_teacher(args.teacher_dir)
    dataset, nfe, M = meta['dataset'], meta['nfe'], meta['n_fine']
    if (args.n_sub % M) and (M % args.n_sub):
        raise SystemExit(f'n_sub={args.n_sub} and M={M}: one must divide the other')
    t_steps = torch.tensor(meta['t_steps'], device=device)
    ch = config.dataset_cfg(dataset)['ch']

    net = load_net(dataset, device)
    lp = lpips.LPIPS(net='vgg', verbose=False).to(device).eval().requires_grad_(False)
    model = InStepCorrector(nfe, ch, args.mode, args.n_sub, args.k, args.hidden, args.mid).to(device)
    params = list(model.parameters())
    n_params = sum(q.numel() for q in params)
    print(f'{dataset} NFE {nfe}, teacher {meta["solver"]} M={M}, {len(batches)} batches; '
          f'mode={args.mode} n_sub={args.n_sub}; corrector parameters {n_params}', flush=True)

    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    gen = torch.Generator().manual_seed(args.seed)
    best, patience, log, t0 = float('inf'), 0, [], time.time()

    for epoch in range(args.epochs):
        model.train()
        total, counted = 0.0, 0
        for bi in torch.randperm(len(batches), generator=gen).tolist():
            data = batches[bi]
            cl = data['class_labels'].to(device) if data['class_labels'] is not None else None
            x = data['x_T'].to(device)
            x_0 = x.clone()
            buffer, history = [x_0], []
            opt.zero_grad(set_to_none=True)
            batch_loss, n_int = 0.0, 0
            for i in range(nfe):
                target = data['intervals'][i].to(device)  # [M + 1, B, C, H, W]
                with torch.no_grad():
                    d_cur = direction(net, x, t_steps[i], cl)
                    U, dp, dnp = model.step_inputs(x, d_cur, x_0, buffer, history)
                x_end, marks = model.interval(x, d_cur, U, dp, dnp, t_steps[i + 1] - t_steps[i], i, record=M)
                losses = []
                for c, xs in marks:
                    tgt = target[c]
                    l2 = ((xs - tgt) ** 2).mean()
                    lpv = lp(xs.clamp(-1, 1), tgt.clamp(-1, 1)).mean()
                    losses.append(l2 + args.lambda_lpips * lpv)
                loss = sum(losses) / len(losses)
                loss.backward()
                batch_loss += loss.item()
                n_int += 1
                buffer.append(d_cur)
                history.append(d_cur)
                x = x_end.detach()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            total += batch_loss / n_int
            counted += 1
        sched.step()
        avg = total / counted
        if not math.isfinite(avg):
            raise RuntimeError(f'non-finite loss {avg} at epoch {epoch}')
        log.append(dict(epoch=epoch, loss=avg, lr=sched.get_last_lr()[0], seconds=round(time.time() - t0, 1)))
        print(f'epoch {epoch:3d} loss {avg:.6f} lr {log[-1]["lr"]:.2e} {log[-1]["seconds"]:.0f}s', flush=True)
        if avg < best:
            best, patience = avg, 0
            torch.save({'model_cfg': model.cfg, 'state_dict': model.state_dict(), 'epoch': epoch,
                        'loss': avg, 'args': vars(args), 'teacher_meta': meta},
                       os.path.join(args.out_dir, 'best.pt'))
        else:
            patience += 1
            if patience >= args.early_stop:
                print(f'early stop at epoch {epoch}', flush=True)
                break

    # Sanity check on the kept model: a short corrected sample is finite.
    model, _ = InStepCorrector.from_checkpoint(os.path.join(args.out_dir, 'best.pt'), device)
    with torch.no_grad():
        check_finite(model.sample(net, batches[0]['x_T'][:8].to(device), t_steps,
                                  None if batches[0]['class_labels'] is None
                                  else batches[0]['class_labels'][:8].to(device)), 'corrected sample')
    summary = dict(args=vars(args), dataset=dataset, nfe=nfe, teacher=meta['solver'], n_fine=M,
                   teacher_dir=args.teacher_dir, n_params=n_params, best_loss=best,
                   epochs_run=len(log), train_seconds=round(time.time() - t0, 1),
                   gpu=torch.cuda.get_device_name(), pca_fallbacks=subspace.FALLBACK_COUNT, log=log)
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(f'done: best loss {best:.6f}, {summary["train_seconds"]:.0f}s', flush=True)


if __name__ == '__main__':
    main()
