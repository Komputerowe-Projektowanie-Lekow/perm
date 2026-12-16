"""Batching helpers."""
import numpy as np
import torch
from .molecular_graph import AM, NF, build_graph_one


def build_graph_arrays(smiles):
    N = len(smiles); GX = np.zeros((N, AM, NF), np.float32); GGD = np.zeros((N, AM, AM), np.uint8); GB = np.zeros((N, AM, AM), np.uint8); GD3 = np.zeros((N, 2, AM, AM), np.float32)
    for k, s in enumerate(smiles):
        GX[k], GGD[k], GB[k], GD3[k] = build_graph_one(s)
    return GX, GGD, GB, GD3


def chunks(n, size):
    for i in range(0, n, size):
        yield slice(i, min(i + size, n))


def eval_poff(poff, desc, fm, mor, NG):
    """Linear read-out of the profile offsets from descriptor / foundation / Morgan blocks (float64, as in the reference)."""
    N = len(desc); G = np.zeros((N, 4, NG), np.float32); D = np.zeros((N, 4, NG), np.float32)
    blks = [desc.astype(np.float64), fm.astype(np.float64), mor.astype(np.float64)]
    for (c, g), mdl in poff.items():
        Xs = np.hstack([np.clip((b - m_.astype(np.float64)) / s_.astype(np.float64), -6, 6) / sc_ for b, (m_, s_, sc_) in zip(blks, mdl["stats_b"])])
        pred = (Xs - mdl["xm"].astype(np.float64)) @ mdl["beta"].astype(np.float64) + mdl["ym"].astype(np.float64)
        (G if g == 0 else D)[:, c, :pred.shape[1]] = (pred - mdl["base"].astype(np.float64)).astype(np.float32)
    return torch.tensor(G), torch.tensor(D)
