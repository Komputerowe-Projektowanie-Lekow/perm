"""Decoding of the raw network outputs into the v1 contract values (student read-out)."""
import numpy as np
import torch


def decode_outputs(o):
    """o: dict returned by the model forward -> numpy values
    log10P_im (neutral, cation) = mean of the direct and the physics-derived (ISD) read-outs; q, ret_tolc, ret_wt = sigmoid of the logits."""
    return dict(im=(0.5 * (o["direct"][:, :2] + o["isd"][:, :2])).float().numpy(), q=torch.sigmoid(o["q"].float().reshape(-1)).numpy(), ret=torch.sigmoid(o["ret"].float()).numpy())
