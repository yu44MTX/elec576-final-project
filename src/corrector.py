"""Two-block in-step corrector and the corrected sampler.

GlobalBlock corrects the state inside the trajectory subspace and LocalBlock adds a
per-pixel correction. The micro-step loop lives in one place and is shared by
training and sampling, so that the two cannot drift apart.
"""
import math

import torch
import torch.nn as nn

from common import direction
from subspace import lift, project, trajectory_basis


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freq = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000) / (half - 1)))
        arg = t[:, None] * freq[None, :]
        return torch.cat([arg.sin(), arg.cos()], dim=-1)


class GlobalBlock(nn.Module):
    """Low-frequency block: an MLP on the k subspace coordinates of the state.

    Inputs: coordinates of the current micro-step state, the micro-step position
    tau in [0, 1), the coarse-interval index, and the coordinates of the current
    and the extrapolated next direction. Output: a correction in the k coordinates.
    """

    def __init__(self, k=4, hidden=128, num_intervals=5, time_dim=32, interval_dim=64):
        super().__init__()
        self.time_embed = SinusoidalEmbedding(time_dim)
        self.interval_embed = nn.Embedding(num_intervals, interval_dim)
        self.mlp = nn.Sequential(
            nn.Linear(3 * k + time_dim + interval_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, k),
        )
        nn.init.zeros_(self.mlp[-1].weight)  # starts as the plain Euler micro-step
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, z, tau, interval, d_proj, d_next_proj):
        idx = torch.full((z.shape[0],), interval, device=z.device, dtype=torch.long)
        h = torch.cat([z, self.time_embed(tau), self.interval_embed(idx), d_proj, d_next_proj], dim=-1)
        return self.mlp(h)


class LocalBlock(nn.Module):
    """High-frequency block: a small 3x3 CNN that outputs a per-pixel correction.

    Inputs: the state, the current direction, and a learned per-interval scalar
    broadcast over the image.
    """

    def __init__(self, ch=3, mid=32, num_intervals=5, interval_dim=64):
        super().__init__()
        self.interval_embed = nn.Embedding(num_intervals, interval_dim)
        self.interval_proj = nn.Linear(interval_dim, 1)
        self.net = nn.Sequential(
            nn.Conv2d(2 * ch + 1, mid, 3, padding=1), nn.SiLU(),
            nn.Conv2d(mid, mid, 3, padding=1), nn.SiLU(),
            nn.Conv2d(mid, mid, 3, padding=1), nn.SiLU(),
            nn.Conv2d(mid, ch, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, d, interval):
        B, _, H, W = x.shape
        idx = torch.full((B,), interval, device=x.device, dtype=torch.long)
        e = self.interval_proj(self.interval_embed(idx)).view(B, 1, 1, 1).expand(B, 1, H, W)
        return self.net(torch.cat([x, d, e], dim=1))


def extrapolate_next(d_cur, history):
    """Linear extrapolation of the next direction, 2 d_i - d_{i-1}."""
    if history:
        return 2.0 * d_cur - history[-1].to(d_cur.device)
    return d_cur


class InStepCorrector(nn.Module):
    """Corrector with optional global and local blocks.

    mode: 'both', 'global' or 'local'. n_sub: micro-steps per coarse step.
    With both blocks zeroed (as at initialization) the sampler is exactly Euler.
    """

    def __init__(self, nfe, ch=3, mode='both', n_sub=50, k=4, hidden=128, mid=32):
        super().__init__()
        if mode not in ('both', 'global', 'local'):
            raise ValueError(f'unknown mode {mode!r}')
        self.cfg = dict(nfe=nfe, ch=ch, mode=mode, n_sub=n_sub, k=k, hidden=hidden, mid=mid)
        self.n_sub, self.k = n_sub, k
        self.global_block = GlobalBlock(k, hidden, nfe) if mode in ('both', 'global') else None
        self.local_block = LocalBlock(ch, mid, nfe) if mode in ('both', 'local') else None

    def step_inputs(self, x, d_cur, x_0, buffer, history):
        """Subspace basis and projected directions for the coarse step at x."""
        if self.global_block is None:
            return None, None, None
        U = trajectory_basis(buffer, d_cur, x, x_0, self.k)
        return U, project(U, d_cur), project(U, extrapolate_next(d_cur, history))

    def interval(self, x, d_cur, U, dp, dnp, dt, i, record=None):
        """Run the n_sub micro-steps of coarse step i.

        record: optional number of equally spaced teacher checkpoints per step (M).
        Returns x and a list of (checkpoint index c in 1..M, state) at every micro-step
        that ends exactly at a teacher checkpoint, i.e. where (j + 1) * M / n_sub is an integer.
        """
        shape, n = x.shape, self.n_sub
        marks = []
        for j in range(n):
            x = x + (dt / n) * d_cur
            if self.global_block is not None:
                tau = torch.full((shape[0],), j / n, device=x.device)
                x = x + lift(U, self.global_block(project(U, x), tau, i, dp, dnp), shape)
            if self.local_block is not None:
                x = x + self.local_block(x, d_cur, i)
            if record and ((j + 1) * record) % n == 0:
                marks.append(((j + 1) * record // n, x))
        return x, marks

    def sample(self, net, x, t_steps, cl=None):
        """Corrected sampler: one denoiser call per coarse step (NFE = len(t_steps) - 1)."""
        if len(t_steps) - 1 != self.cfg['nfe']:
            raise ValueError(f"corrector trained for NFE {self.cfg['nfe']}, got {len(t_steps) - 1}")
        x_0 = x.clone()
        buffer, history = [x_0], []
        for i, (tc, tn) in enumerate(zip(t_steps[:-1], t_steps[1:])):
            d_cur = direction(net, x, tc, cl)
            U, dp, dnp = self.step_inputs(x, d_cur, x_0, buffer, history)
            x, _ = self.interval(x, d_cur, U, dp, dnp, tn - tc, i)
            buffer.append(d_cur)
            history.append(d_cur)
        return x

    @classmethod
    def from_checkpoint(cls, path, device):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = cls(**ckpt['model_cfg']).to(device)
        model.load_state_dict(ckpt['state_dict'])
        return model.eval(), ckpt
