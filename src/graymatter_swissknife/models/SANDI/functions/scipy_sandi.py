"""
Apache-2.0 license

Copyright (c) 2023 Quentin Uhl, Ileana O. Jelescu
sandi_signal function is adapted and optimized from the code of Marco Palombo, PalomboM@cardiff.ac.uk

Please cite
"SANDI: A compartment-based model for non-invasive apparent soma and neurite imaging by diffusion MRI"
NeuroImage, Volume 215, 116835 (2020).
https://doi.org/10.1016/j.neuroimage.2020.116835
"""

import numpy as np
import scipy.special
from ....models.struct_functions.scipy_sphere import sphere_murdaycotts, sphere_jacobian


def neurite_signal(Di, b):
    # return np.sqrt(np.pi / (4 * b * Di))*scipy.special.erf(np.sqrt(b * Di))
    return np.divide(
        np.sqrt(np.pi) * scipy.special.erf(np.sqrt(b * Di)),
        np.sqrt(4 * b * Di),
        out=np.ones_like(b).astype(float),
        where=Di * b != 0,
    )


def neurite_jacobian(Di, b):
    # return(np.exp(-b*Di)/(2*Di) - 1/4*np.sqrt(np.pi/(b*Di))/Di*scipy.special.erf(np.sqrt(b*Di)))
    return np.divide(np.exp(-b * Di), 2 * Di, out=np.zeros_like(b).astype(float), where=Di * b != 0) - np.divide(
        1 / 4 * np.sqrt(np.pi) * scipy.special.erf(np.sqrt(b * Di)),
        np.sqrt(b * Di) * Di,
        out=np.zeros_like(b).astype(float),
        where=Di * b != 0,
    )


def extracellular_signal(De, b):
    return np.exp(-b * De)


def extracellular_jacobian(De, b):
    return -b * np.exp(-b * De)


#######################################################################################################################
# Sandi Model
#######################################################################################################################


def sandi_signal(Di, De, f, rs, fs, b, delta, small_delta):
    s_sphere = sphere_murdaycotts(rs, 3, b, delta, small_delta)
    s_neurite = neurite_signal(Di, b)
    s_extracellular = extracellular_signal(De, b)
    return f * (fs * s_sphere + (1 - fs) * s_neurite) + (1 - f) * s_extracellular


def sandi_signal_from_vector(param, b, delta, small_delta):
    # param: [Di, De, f, rs, fs]
    return sandi_signal(param[0], param[1], param[2], param[3], param[4], b, delta, small_delta)


def sandi_signal_batch(params, b, delta, small_delta):
    """Exact batched SANDI signal evaluation for `params` of shape (P, 5) = [Di, De, f, rs, fs]."""
    params = np.asarray(params, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    out_shape = b_arr.shape
    b_flat = b_arr.ravel()
    delta_flat = np.broadcast_to(np.asarray(delta, dtype=np.float64), out_shape).ravel()
    sdelta_flat = np.broadcast_to(np.asarray(small_delta, dtype=np.float64), out_shape).ravel()

    Di = params[:, 0:1]
    De = params[:, 1:2]
    f = params[:, 2:3]
    rs = params[:, 3]
    fs = params[:, 4:5]

    # Compute Murday-Cotts sphere signal once per unique radius
    unique_r, inv_idx = np.unique(rs, return_inverse=True)
    sphere_table = np.empty((len(unique_r), len(b_flat)), dtype=np.float64)
    for idx, r_val in enumerate(unique_r):
        sphere_table[idx] = sphere_murdaycotts(float(r_val), 3.0, b_flat, delta_flat, sdelta_flat)
    s_sphere = sphere_table[inv_idx]

    b_row = b_flat[None, :]
    bd = Di * b_row
    s_neurite = np.divide(
        np.sqrt(np.pi) * scipy.special.erf(np.sqrt(bd)),
        np.sqrt(4.0 * bd),
        out=np.ones_like(bd, dtype=np.float64),
        where=bd != 0,
    )
    s_extra = np.exp(-De * b_row)
    res = f * (fs * s_sphere + (1.0 - fs) * s_neurite) + (1.0 - f) * s_extra
    return res.reshape((params.shape[0],) + out_shape)


#######################################################################################################################
# Sandi signal & jacobian concatenated
#######################################################################################################################


def sandi_jacobian(Di, De, f, rs, fs, b, delta, small_delta):
    b_arr = np.asarray(b, dtype=np.float64)
    # Compute neurite (erf) and extracellular (exp) signals and derivatives in one pass each
    bd = b_arr * Di
    nz = bd != 0.0
    sqrt_bd = np.sqrt(np.where(nz, bd, 1.0))
    erf_sqrt_bd = np.where(nz, scipy.special.erf(sqrt_bd), 0.0)
    s_neurite = np.where(nz, (0.5 * np.sqrt(np.pi)) * erf_sqrt_bd / sqrt_bd, 1.0)
    s_neurite_jac = np.where(
        nz,
        (np.exp(-bd) - s_neurite) / (2.0 * Di),
        0.0,
    )
    s_extracellular = np.exp(-b_arr * De)
    s_extracellular_jac = -b_arr * s_extracellular
    s_sphere, s_sphere_jac = sphere_jacobian(rs, 3.0, b_arr, delta, small_delta)

    signal = f * (fs * s_sphere + (1.0 - fs) * s_neurite) + (1.0 - f) * s_extracellular
    jacobian = np.empty(signal.shape + (5,), dtype=np.float64)
    jacobian[..., 0] = f * (1.0 - fs) * s_neurite_jac
    jacobian[..., 1] = (1.0 - f) * s_extracellular_jac
    jacobian[..., 2] = fs * s_sphere + (1.0 - fs) * s_neurite - s_extracellular
    jacobian[..., 3] = f * fs * s_sphere_jac
    jacobian[..., 4] = f * (s_sphere - s_neurite)
    return signal, jacobian


def sandi_jacobian_from_vector(param, b, delta, small_delta):
    # param: [tex, Di, De, De, f, rs, fs]
    return sandi_jacobian(param[0], param[1], param[2], param[3], param[4], b, delta, small_delta)


#######################################################################################################################
# Optimized Sandi for computation of MSE jacobian
#######################################################################################################################


broad5 = lambda matrix: np.tile(matrix[..., np.newaxis], 5)


def sandi_mse_and_jacobian(param, b, delta, small_delta, Y, protocol_ndim=2):
    sandi_vec, sandi_vec_jac = sandi_jacobian_from_vector(param, b, delta, small_delta)
    diff = sandi_vec - Y
    mse = float(np.sum(np.square(diff)))
    if protocol_ndim == 1:
        mse_jacobian = 2.0 * (diff @ sandi_vec_jac)
    elif protocol_ndim == 2:
        mse_jacobian = np.sum(2.0 * sandi_vec_jac * diff[..., np.newaxis], axis=(0, 1))
    else:
        raise NotImplementedError
    return mse, mse_jacobian


def sandi_optimized_mse_jacobian(param, b, delta, small_delta, Y, protocol_ndim=2):
    _, mse_jacobian = sandi_mse_and_jacobian(param, b, delta, small_delta, Y, protocol_ndim=protocol_ndim)
    return mse_jacobian
