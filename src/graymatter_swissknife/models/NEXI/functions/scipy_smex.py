"""
Apache-2.0 license

Copyright (c) 2023-2026 Quentin Uhl, Ileana O. Jelescu

Please cite:
"Diffusion time dependence, power-law scaling, and exchange in gray matter"
Jonas L. Olesen, Leif Østergaard, Noam Shemesh, Sune N. Jespersen
NeuroImage, Volume 251, 118976 (2022).
https://doi.org/10.1016/j.neuroimage.2022.118976

"Human gray matter microstructure mapped using neurite exchange imaging (NEXI) on a clinical scanner"
Quentin Uhl, Tommaso Pavan, Thorsten Feiweier, Gian Franco Piredda, Ileana O. Jelescu
Imaging Neuroscience (2025).
https://doi.org/10.1162/IMAG.a.32

---

Drop-in SMEX forward model & Jacobian interface backed by the fast exact SMEX solver (`smex_fast.py`).

The original pre-v2.0.0 SciPy implementation is preserved unmodified in `scipy_smex_legacy.py`.
"""

import numpy as np
from .smex_fast import (
    smex_fast_signal,
    smex_fast_signal_and_jacobian,
    smex_fast_batch,
)


def smex_signal(tex, Di, De, fi, b, delta, small_delta):
    return smex_fast_signal(tex, Di, De, fi, b, delta, small_delta)


def smex_signal_from_vector(param, b, delta, small_delta):
    return smex_fast_signal(param[0], param[1], param[2], param[3], b, delta, small_delta)


def smex_jacobian_concatenated(tex, Di, De, fi, b, delta, small_delta):
    return smex_fast_signal_and_jacobian(tex, Di, De, fi, b, delta, small_delta)


def smex_jacobian(tex, Di, De, fi, b, delta, small_delta):
    _, jac = smex_fast_signal_and_jacobian(tex, Di, De, fi, b, delta, small_delta)
    return jac


def smex_jacobian_from_vector(param, b, delta, small_delta):
    return smex_jacobian(param[0], param[1], param[2], param[3], b, delta, small_delta)


def smex_jacobian_concatenated_from_vector(param, acq_parameters):
    return smex_fast_signal_and_jacobian(
        param[0],
        param[1],
        param[2],
        param[3],
        acq_parameters.b,
        acq_parameters.delta,
        acq_parameters.small_delta,
    )


def smex_optimized_mse_jacobian(parameters, acq_parameters, signal_gt):
    signal_vec, jac_vec = smex_jacobian_concatenated_from_vector(parameters, acq_parameters)
    resid = signal_vec - signal_gt
    axes = tuple(range(resid.ndim))
    return np.sum(2.0 * jac_vec * resid[..., np.newaxis], axis=axes)


def smex_signal_batch(params, b, delta, small_delta):
    return smex_fast_batch(params, b, delta, small_delta)
