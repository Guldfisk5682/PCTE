"""Single-source source-enhanced pseudo-labels, soft cross-entropy, and exact EMD."""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix
import torch
from torch.nn import functional as F

try:
    import ot as _pot
except ImportError:
    _pot = None

_EMD_CONSTRAINT_CACHE = {}


def _emd_equality_matrix(rows: int, cols: int) -> csc_matrix:
    key = (rows, cols)
    cached = _EMD_CONSTRAINT_CACHE.get(key)
    if cached is not None:
        return cached
    row_idx_a = np.repeat(np.arange(rows), cols)
    col_idx_a = np.arange(rows * cols)
    row_idx_b = rows + np.tile(np.arange(cols), rows)
    col_idx_b = np.arange(rows * cols)
    all_rows = np.concatenate((row_idx_a, row_idx_b))
    all_cols = np.concatenate((col_idx_a, col_idx_b))
    matrix = csc_matrix(
        (np.ones(2 * rows * cols, dtype=np.float64), (all_rows, all_cols)),
        shape=(rows + cols, rows * cols),
    )
    _EMD_CONSTRAINT_CACHE[key] = matrix
    return matrix


def exact_emd2(cost_matrix: torch.Tensor) -> torch.Tensor:
    """Compute exact uniform-marginal Earth Mover's Distance with Envelope-Theorem gradients."""
    if cost_matrix.ndim != 2 or cost_matrix.shape[0] < 1 or cost_matrix.shape[1] < 1:
        raise ValueError("cost_matrix must be a nonempty 2D tensor")
    if not torch.isfinite(cost_matrix).all():
        raise ValueError("cost_matrix contains nonfinite values")

    rows, cols = cost_matrix.shape
    with torch.no_grad():
        cost_np = cost_matrix.detach().cpu().to(torch.float64).numpy()
        a_np = np.full(rows, 1.0 / rows, dtype=np.float64)
        b_np = np.full(cols, 1.0 / cols, dtype=np.float64)
        if _pot is not None:
            plan_np = _pot.emd(a_np, b_np, cost_np, numItermax=500000)
        else:
            a_eq = _emd_equality_matrix(rows, cols)
            b_eq = np.concatenate((a_np, b_np))
            res = linprog(cost_np.ravel(), A_eq=a_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
            if not res.success:
                raise RuntimeError(f"exact EMD solver failed: {res.message}")
            plan_np = res.x.reshape(rows, cols)
        plan = torch.as_tensor(plan_np, device=cost_matrix.device, dtype=cost_matrix.dtype).detach()
    return (plan * cost_matrix).sum()


@torch.no_grad()
def compute_spl_soft_targets(image_features, base_features, source_features, scale):
    similarities = 0.5 * (image_features @ base_features.T) + 0.5 * (image_features @ source_features.T)
    return (scale * similarities).softmax(dim=-1).detach()


def soft_cross_entropy(logits, probabilities):
    return -(probabilities.detach() * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
