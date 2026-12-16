"""Prediction intervals and calibration.

pi90: constant half-widths (log10 P units) derived from cross-validation of the reference Perm-1 route (neutral 1.53, cation 1.77);
the width does not depend on the molecule. Taken over unchanged for perm-1-mono (not re-estimated on the distilled checkpoint).
Retention outputs (q, ret_tolc, ret_wt): Platt calibration of the reference route is baked into perm-1-mono by distillation;
there is no Platt step at inference time.
"""
PI90_HALFWIDTH = {"log10P_im_neutral": 1.53, "log10P_im_cation": 1.77}


def add_pi90(table, halfwidth=PI90_HALFWIDTH):
    for c, hw in halfwidth.items():
        table["pi90_lo_" + c] = table[c] - hw; table["pi90_hi_" + c] = table[c] + hw
    return table
