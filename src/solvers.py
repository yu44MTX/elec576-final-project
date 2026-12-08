"""Training-free ODE samplers used as baselines and as the teacher.

All samplers take x at the first noise level (x = noise * t_steps[0]) and return
x at the last one. NFE = number of denoiser calls = len(t_steps) - 1 for all of them.
"""
import torch

from common import direction

# Fixed Adams-Bashforth weights used by iPNDM (Zhang & Chen, 2023), order capped at 4.
AB_WEIGHTS = {
    1: [1.0],
    2: [3 / 2, -1 / 2],
    3: [23 / 12, -16 / 12, 5 / 12],
    4: [55 / 24, -59 / 24, 37 / 24, -9 / 24],
}


def ab_combine(d, history):
    """Multistep direction from the current direction d and past ones (newest last)."""
    order = min(len(history) + 1, 4)
    w = AB_WEIGHTS[order]
    out = w[0] * d
    for k in range(1, order):
        out = out + w[k] * history[-k]
    return out


@torch.no_grad()
def euler(net, x, t_steps, cl=None):
    """First-order Euler; in the EDM parameterization this is identical to DDIM."""
    for tc, tn in zip(t_steps[:-1], t_steps[1:]):
        x = x + (tn - tc) * direction(net, x, tc, cl)
    return x


@torch.no_grad()
def ipndm(net, x, t_steps, cl=None):
    """iPNDM: Adams-Bashforth multistep on the raw directions, order up to 4."""
    history = []
    for tc, tn in zip(t_steps[:-1], t_steps[1:]):
        d = direction(net, x, tc, cl)
        x = x + (tn - tc) * ab_combine(d, history)
        history = (history + [d])[-3:]
    return x


@torch.no_grad()
def dpmpp_2m(net, x, t_steps, cl=None, lower_order_final=False):
    """DPM-Solver++(2M) with data prediction, lambda = -log(sigma) (Lu et al., 2022b).

    lower_order_final=True makes the last step first order when there are fewer
    than 10 steps, as in the official implementation; the default (False) is the
    k-diffusion variant. Both are evaluated; the stronger one is the reported baseline.
    """
    n = len(t_steps) - 1
    denoised_prev, h_prev = None, None
    for i, (tc, tn) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        denoised = net(x, tc, class_labels=cl) if cl is not None else net(x, tc)
        h = torch.log(tc) - torch.log(tn)
        first_order = denoised_prev is None or (lower_order_final and n < 10 and i == n - 1)
        if first_order:
            d_use = denoised
        else:
            r = h_prev / h
            d_use = (1 + 1 / (2 * r)) * denoised - (1 / (2 * r)) * denoised_prev
        x = (tn / tc) * x + (1 - tn / tc) * d_use
        denoised_prev, h_prev = denoised, h
    return x


BASELINES = {
    'euler': euler,
    'ipndm': ipndm,
    'dpmpp2m': dpmpp_2m,
    'dpmpp2m_lof': lambda net, x, t, cl=None: dpmpp_2m(net, x, t, cl, lower_order_final=True),
}


def fine_schedule(t_steps, n_fine):
    """Split each coarse interval into n_fine equal sub-intervals in sigma.

    Returns the fine schedule and, for every coarse interval i, the indices of its
    n_fine + 1 fine points (start and end included).
    """
    pts = [t_steps[0:1]]
    for i in range(len(t_steps) - 1):
        frac = torch.linspace(0, 1, n_fine + 1, device=t_steps.device, dtype=t_steps.dtype)[1:]
        pts.append(t_steps[i] + frac * (t_steps[i + 1] - t_steps[i]))
    t_fine = torch.cat(pts)
    idx = [list(range(i * n_fine, (i + 1) * n_fine + 1)) for i in range(len(t_steps) - 1)]
    return t_fine, idx


@torch.no_grad()
def teacher(net, x, t_steps, solver='ipndm', n_fine=10, cl=None, record=False):
    """Reference solution: `solver` on the fine schedule (n_fine x NFE calls).

    With record=True also returns the states at all fine points, on the CPU.
    The multistep history runs across coarse-interval boundaries.
    """
    if solver not in ('ipndm', 'euler'):
        raise ValueError(f'unknown teacher solver {solver!r}')
    t_fine, _ = fine_schedule(t_steps, n_fine)
    states = [x.cpu()] if record else None
    history = []
    for tc, tn in zip(t_fine[:-1], t_fine[1:]):
        d = direction(net, x, tc, cl)
        if solver == 'euler':
            x = x + (tn - tc) * d
        else:
            x = x + (tn - tc) * ab_combine(d, history)
            history = (history + [d])[-3:]
        if record:
            states.append(x.cpu())
    return (x, states) if record else x
