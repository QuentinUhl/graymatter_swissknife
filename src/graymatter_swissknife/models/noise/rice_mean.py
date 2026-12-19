# SPDX-FileCopyrightText: 2023-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""Analytical expectation and Jacobian of the Rice distribution for forward-model Rician noise correction.

Notes on powder averaging and order of operations
-------------------------------------------------
In the `*RiceMean` models, `rice_mean(nu, sigma)` is intentionally applied *after* the spherical /
powder average (`nu = bar_S`), using the **single-volume** normalized noise standard deviation
`sigma` (not `sigma / sqrt(N_dir)`):

- Averaging `N_dir` independent Rician measurements reduces the *variance* by `N_dir`, while the
  expected value remains `mean_k(rice_mean(S_true(g_k), sigma))` with the original single-volume `sigma`.
- For quasi-isotropic gray matter voxels (low FA), `S_true(g_k) ~= bar_S` across gradient directions,
  so `mean_k(rice_mean(S_true(g_k), sigma)) ~= rice_mean(bar_S, sigma)`.
- Do NOT move `rice_mean` inside the neurite orientation integral `integral_0^1 M(x) dx`: that integral
  represents intra-voxel orientation averaging occurring physically *before* noise is added; placing
  `rice_mean` inside it would erroneously model a perfectly coherent fiber bundle (FA = 1) and
  overestimate the Rician floor in gray matter.
- In strongly anisotropic voxels (high FA, e.g. white matter), Jensen's inequality implies
  `rice_mean(bar_S, sigma) < mean_k(rice_mean(S_true(g_k), sigma))`. For anisotropic tissue or
  real-valued (phase-corrected) DWI data, use phase-corrected data with `estimate_model_noiseless`.
"""

from functools import lru_cache
import numpy as np
from scipy.special import hyp1f1

RICE_U_MAX = 24.0
RICE_N_LUT = 4097


@lru_cache(maxsize=1)
def get_rice_hermite_lut():
    """Precompute exact cubic-Hermite lookup tables for g(u) and g'(u).

    Here ``g(u) = sqrt(pi/2) * 1F1(-1/2, 1, -u^2/2)`` so that
    ``rice_mean(nu, sigma) = sigma * g(|nu| / sigma)`` and
    ``d(rice_mean)/d(nu) = sign(nu) * g'(|nu| / sigma)``.

    Paired with the 4-term asymptotic expansion for ``u >= 24``, both value
    and derivative achieve max relative error ``< 2e-12`` for all ``u >= 0``.
    """
    u_grid = np.linspace(0.0, RICE_U_MAX, RICE_N_LUT, dtype=np.float64)
    h = RICE_U_MAX / (RICE_N_LUT - 1)
    x_grid = -0.5 * u_grid * u_grid
    sqrt_pi_2 = np.sqrt(np.pi / 2.0)

    f_m05 = hyp1f1(-0.5, 1.0, x_grid)
    f_p05 = hyp1f1(0.5, 2.0, x_grid)
    f_p15 = hyp1f1(1.5, 3.0, x_grid)

    g_vals = np.ascontiguousarray(sqrt_pi_2 * f_m05, dtype=np.float64)
    gp_vals = np.ascontiguousarray(sqrt_pi_2 * 0.5 * u_grid * f_p05, dtype=np.float64)
    gpp_vals = sqrt_pi_2 * (0.5 * f_p05 - 0.125 * (u_grid * u_grid) * f_p15)

    gp_h = np.ascontiguousarray(gp_vals * h, dtype=np.float64)
    gpp_h = np.ascontiguousarray(gpp_vals * h, dtype=np.float64)
    return g_vals, gp_h, gp_vals, gpp_h, 1.0 / h


def _eval_g_and_gp(u, need_deriv=False):
    """Evaluate g(u) (and optionally g'(u)) for non-negative array u via Hermite LUT + asymptotics."""
    g_vals, gp_h, gp_vals, gpp_h, inv_h = get_rice_hermite_lut()
    u_arr = np.asarray(u, dtype=np.float64)
    g_out = np.empty_like(u_arr, dtype=np.float64)
    gp_out = np.empty_like(u_arr, dtype=np.float64) if need_deriv else None

    m_lut = u_arr < RICE_U_MAX
    if np.all(m_lut):
        pos = u_arr * inv_h
        idx = np.minimum(pos.astype(np.int64), RICE_N_LUT - 2)
        t = pos - idx
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        g_out = h00 * g_vals[idx] + h10 * gp_h[idx] + h01 * g_vals[idx + 1] + h11 * gp_h[idx + 1]
        if need_deriv:
            gp_out = h00 * gp_vals[idx] + h10 * gpp_h[idx] + h01 * gp_vals[idx + 1] + h11 * gpp_h[idx + 1]
        return g_out, gp_out

    if np.any(m_lut):
        ul = u_arr[m_lut]
        pos = ul * inv_h
        idx = np.minimum(pos.astype(np.int64), RICE_N_LUT - 2)
        t = pos - idx
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        g_out[m_lut] = h00 * g_vals[idx] + h10 * gp_h[idx] + h01 * g_vals[idx + 1] + h11 * gp_h[idx + 1]
        if need_deriv and gp_out is not None:
            gp_out[m_lut] = h00 * gp_vals[idx] + h10 * gpp_h[idx] + h01 * gp_vals[idx + 1] + h11 * gpp_h[idx + 1]

    m_asym = ~m_lut
    if np.any(m_asym):
        ua = u_arr[m_asym]
        inv_u2 = 1.0 / (ua * ua)
        g_out[m_asym] = ua * (1.0 + inv_u2 * (0.5 + inv_u2 * (0.125 + inv_u2 * (0.1875 + inv_u2 * (75.0 / 128.0)))))
        if need_deriv and gp_out is not None:
            gp_out[m_asym] = 1.0 - inv_u2 * (0.5 + inv_u2 * (0.375 + inv_u2 * (0.9375 + inv_u2 * (525.0 / 128.0))))

    return g_out, gp_out


def l12(x):
    # Confluent hypergeometric function of the first kind, or Kummer's function
    return hyp1f1(-0.5, 1, x)


def l12_derivate(x):
    # Derivative of the confluent hypergeometric function of the first kind, or Kummer's function
    return -0.5 * hyp1f1(0.5, 2, x)


def rice_mean(nu, sigma):
    """
    Mean/Expectation of the Rice distribution (accelerated via exact cubic-Hermite LUT).

    :param nu: array_like, shape (n_samples, ), mean of the Gaussian distribution
    :param sigma: scalar or array_like with shape (n_samples, ), standard deviation of the Gaussian distribution
    """
    nu_arr = np.asarray(nu, dtype=np.float64)
    # Scalar case
    if np.isscalar(sigma):
        sig = float(sigma)
        if sig == 0.0:
            return nu_arr
        g_val, _ = _eval_g_and_gp(np.abs(nu_arr) / sig, need_deriv=False)
        return sig * g_val
    # Array case
    sig_arr = np.asarray(sigma, dtype=np.float64)
    zero_mask = sig_arr == 0.0
    safe_sig = np.where(zero_mask, 1.0, sig_arr)
    g_val, _ = _eval_g_and_gp(np.abs(nu_arr) / safe_sig, need_deriv=False)
    return np.where(zero_mask, nu_arr, sig_arr * g_val)


def rice_mean_and_jacobian(nu, sigma, dnu):
    """
    Mean/Expectation of the Rice distribution and its Jacobian, evaluated jointly
    via the exact cubic-Hermite LUT (< 2e-12 relative error vs hyp1f1).

    :param nu: array_like, shape (..., ), mean of the Gaussian distribution
    :param sigma: scalar or array_like matching `nu`, standard deviation of the Gaussian distribution
    :param dnu: array_like, shape (..., n_parameters), Jacobian of `nu`
    """
    nu_arr = np.asarray(nu, dtype=np.float64)
    dnu_arr = np.asarray(dnu, dtype=np.float64)
    out_jac = np.empty(dnu_arr.shape[:-1] + (dnu_arr.shape[-1] + 1,), dtype=np.float64)
    out_jac[..., -1] = 0.0

    # Scalar case
    if np.isscalar(sigma):
        sig = float(sigma)
        if sig == 0.0:
            out_jac[..., :-1] = dnu_arr
            return nu_arr, out_jac
        g_val, gp_val = _eval_g_and_gp(np.abs(nu_arr) / sig, need_deriv=True)
        mu = sig * g_val
        factor = np.where(nu_arr < 0.0, -gp_val, gp_val)
        out_jac[..., :-1] = factor[..., np.newaxis] * dnu_arr
        return mu, out_jac

    # Array case
    sig_arr = np.asarray(sigma, dtype=np.float64)
    zero_mask = sig_arr == 0.0
    safe_sig = np.where(zero_mask, 1.0, sig_arr)
    g_val, gp_val = _eval_g_and_gp(np.abs(nu_arr) / safe_sig, need_deriv=True)
    mu = np.where(zero_mask, nu_arr, sig_arr * g_val)
    signed_gp = np.where(nu_arr < 0.0, -gp_val, gp_val)
    factor = np.where(zero_mask, 1.0, signed_gp)
    out_jac[..., :-1] = factor[..., np.newaxis] * dnu_arr
    return mu, out_jac


broad5 = lambda matrix: np.tile(matrix[..., np.newaxis], 5)
broad6 = lambda matrix: np.tile(matrix[..., np.newaxis], 6)
