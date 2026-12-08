"""Low-dimensional subspace of the sampling trajectory, built on the fly.

Follows PAS (Wang et al., 2025): the basis starts from the current direction, adds the top principal directions
of the past directions, and is orthonormalized with Gram-Schmidt.
"""
import warnings

import torch

# How often torch.pca_lowrank failed and random directions were used instead.
FALLBACK_COUNT = 0


def gram_schmidt(vectors, reference=None):
    """Orthonormal basis [B, m, D] from a list of [B, D] vectors.

    Every vector after the first gets the sign that makes its inner product with
    `reference` positive, so that the coordinates mean the same across samples.
    """
    basis = []
    for i, v in enumerate(vectors):
        u = v.clone()
        for b in basis:
            u = u - (b * u).sum(1, keepdim=True) / ((b * b).sum(1, keepdim=True) + 1e-8) * b
        u = u / (u.norm(dim=1, keepdim=True) + 1e-8)
        if reference is not None and i > 0:
            u = torch.where((reference * u).sum(1, keepdim=True) > 0, u, -u)
        basis.append(u)
    return torch.stack(basis, dim=1)


def trajectory_basis(buffer, d_cur, x_cur, x_0, k):
    """Basis U [B, k, D] for the coarse step that starts at x_cur.

    buffer: past vectors on the trajectory (x_0 first, then earlier directions), [B, C, H, W] each.
    d_cur:  direction at x_cur. The first basis vector is d_cur / |d_cur|.
    """
    global FALLBACK_COUNT
    B = d_cur.shape[0]
    d_flat = d_cur.reshape(B, -1)
    reference = x_cur.reshape(B, -1) - x_0.reshape(B, -1)
    v1 = d_flat / (d_flat.norm(dim=1, keepdim=True) + 1e-8)
    if k == 1:
        return v1.unsqueeze(1)

    rows = [b.to(d_cur.device).reshape(B, -1) for b in buffer] + [d_flat]
    data = torch.stack(rows, dim=1)  # [B, n_points, D]
    n_comp = min(k - 1, data.shape[1])
    pcs = []
    if n_comp > 0 and data.shape[1] > 1:
        centered = data - data.mean(dim=1, keepdim=True)
        try:
            _, _, V = torch.pca_lowrank(centered, q=n_comp)
            pcs = [V[:, :, i] for i in range(n_comp)]
        except (RuntimeError, ValueError, torch.linalg.LinAlgError) as err:
            FALLBACK_COUNT += 1
            warnings.warn(f'pca_lowrank failed ({err}); using random directions '
                          f'(fallback #{FALLBACK_COUNT})')
            pcs = [torch.randn_like(d_flat) for _ in range(n_comp)]
    vectors = [v1] + pcs
    while len(vectors) < k:
        vectors.append(torch.randn_like(d_flat))
    return gram_schmidt(vectors[:k], reference=reference)


def project(U, x):
    """Coordinates of x [B, C, H, W] in the basis U [B, k, D] -> [B, k]."""
    B = x.shape[0]
    return torch.bmm(U, x.reshape(B, -1, 1)).squeeze(-1)


def lift(U, z, shape):
    """Vector in image space [B, C, H, W] from coordinates z [B, k]."""
    return torch.bmm(z.unsqueeze(1), U).squeeze(1).reshape(shape)
