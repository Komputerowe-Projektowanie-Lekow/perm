"""Prediction intervals, S3 decision sets and calibration.

pi90: constant half-widths (log10 P units) derived from cross-validation of the reference Perm-1 route (neutral 1.53, cation 1.77);
the width does not depend on the molecule. Taken over unchanged for perm-1-mono (not re-estimated on the distilled checkpoint).
Retention outputs (q, ret_tolc, ret_wt): Platt calibration of the reference route is baked into perm-1-mono by distillation;
there is no Platt step at inference time.
S3 decision sets (contract v1.1): the S3 labels are binary, so a numeric interval is not defined for them. Instead each S3 output gets a Mondrian
(class-conditional) conformal decision at the 90 % level: negative / positive / uncertain, from two cut points per task stored in
configs/calibration.json (`s3_sets90`). `uncertain` means neither class can be excluded at the 90 % level; it is not a mean or an interval.
"""
import numpy as np

PI90_HALFWIDTH = {"log10P_im_neutral": 1.53, "log10P_im_cation": 1.77}
S3_TASKS = ("q", "ret_tolc", "ret_wt")
S3_SET_COLUMNS = [t + "_set90" for t in S3_TASKS]


def add_pi90(table, halfwidth=PI90_HALFWIDTH):
    for c, hw in halfwidth.items():
        table["pi90_lo_" + c] = table[c] - hw; table["pi90_hi_" + c] = table[c] + hw
    return table


def s3_sets_config(calibration):
    """The validated `s3_sets90` block of configs/calibration.json (needs the weights repository of release 1.1.0 or later)."""
    if "s3_sets90" not in calibration:
        raise ValueError("configs/calibration.json has no 's3_sets90' block: this code needs the perm weights repository of release 1.1.0 or later")
    cfg = calibration["s3_sets90"]
    for t in S3_TASKS:
        c = cfg["tasks"][t]
        if not 0.0 <= c["low"] <= c["high"] <= 1.0:
            raise ValueError(f"s3_sets90.{t}: invalid cut points low={c['low']}, high={c['high']}")
    return cfg


def s3_set90(p, low, high):
    """negative if p < low, positive if p > high, uncertain if low <= p <= high (the cut points themselves are uncertain); None if p is NaN."""
    p = np.asarray(p, float); out = np.full(p.shape, None, dtype=object); ok = ~np.isnan(p)
    out[ok & (p < low)] = "negative"; out[ok & (p > high)] = "positive"; out[ok & (p >= low) & (p <= high)] = "uncertain"
    return out


def add_s3_sets(table, cfg):
    for t in S3_TASKS:
        c = cfg["tasks"][t]; table[t + "_set90"] = s3_set90(table[t].to_numpy(float), c["low"], c["high"])
    return table
