# SPDX-FileCopyrightText: 2023-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Any
import numpy as np

nb: Any = None
try:
    import numba as _numba

    nb = _numba
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

# Precomputed spherical Bessel roots (first 63 roots of alpha * J'_{3/2}(alpha) - 1/2 J_{3/2}(alpha) = 0)
_SPHERE_ALPHA = np.ascontiguousarray(
    [
        2.0815759778181,
        5.940369990572712,
        9.205840142936665,
        12.404445021901974,
        15.579236410387185,
        18.742645584774756,
        21.899696479492778,
        25.052825280992952,
        28.203361003952356,
        31.352091726564478,
        34.499514921366952,
        37.645960323086392,
        40.791655231271882,
        43.936761471419779,
        47.081397412154182,
        50.225651649183071,
        53.369591820490818,
        56.513270462198577,
        59.656729003527936,
        62.800000556519777,
        65.94311190465524,
        69.086084946645187,
        72.228937762015434,
        75.371685409287323,
        78.514340531930912,
        81.656913824036792,
        84.799414392202507,
        87.941850039659869,
        91.084227491468639,
        94.226552574568288,
        97.368830362900979,
        100.511065295271166,
        103.653261271734152,
        106.795421732944149,
        109.937549725876437,
        113.079647958579201,
        116.221718846032573,
        119.363764548756691,
        122.505787005472015,
        125.647787960854458,
        128.789768989223461,
        131.931731514842539,
        135.07367682938397,
        138.215606107009307,
        141.357520417436831,
        144.49942073730486,
        147.641307960078819,
        150.783182904723986,
        153.925046323311989,
        157.066898907714517,
        160.208741295510009,
        163.350574075206424,
        166.492397790873781,
        169.634212946261414,
        172.776020008465338,
        175.917819411202572,
        179.059611557740794,
        182.201396823524391,
        185.343175558533943,
        188.48494808940859,
        191.626714721360713,
        194.768475739904318,
        197.910231412418966,
    ],
    dtype=np.float64,
)
_SPHERE_ALPHA2 = np.ascontiguousarray(_SPHERE_ALPHA * _SPHERE_ALPHA, dtype=np.float64)
_SPHERE_W = np.ascontiguousarray(2.0 / (_SPHERE_ALPHA**6 * (_SPHERE_ALPHA2 - 2.0)), dtype=np.float64)
_SPHERE_WA2 = np.ascontiguousarray(_SPHERE_W * _SPHERE_ALPHA2, dtype=np.float64)


if HAS_NUMBA:

    @nb.njit(cache=True, fastmath=False)
    def _sphere_signal_nb(r, D0, b_f, bd_f, sd_f, a2, w):
        m = b_f.shape[0]
        n_roots = a2.shape[0]
        out = np.empty(m, dtype=np.float64)
        t_ref = (r * r) / D0
        inv_t_ref = 1.0 / t_ref
        t_ref3_D0 = D0 * t_ref * t_ref * t_ref
        for j in range(m):
            bj = b_f[j]
            if bj == 0.0:
                out[j] = 1.0
                continue
            sdj = sd_f[j]
            bdj = bd_f[j]
            g2 = bj / ((bdj - sdj / 3.0) * sdj * sdj)
            bar_sd = sdj * inv_t_ref
            bar_bd = bdj * inv_t_ref
            bar_diff = bar_bd - bar_sd
            s = 0.0
            for k in range(n_roots):
                a2k = a2[k]
                e1 = math.exp(-a2k * bar_sd)
                e2 = math.exp(-a2k * bar_bd)
                ep = e1 * e2
                em = math.exp(-a2k * bar_diff)
                s += w[k] * (-2.0 + 2.0 * a2k * bar_sd + 2.0 * (e1 + e2) - ep - em)
            out[j] = math.exp(-s * t_ref3_D0 * g2)
        return out

    @nb.njit(cache=True, fastmath=False)
    def _sphere_signal_and_jac_nb(r, D0, b_f, bd_f, sd_f, a2, w, wa2):
        m = b_f.shape[0]
        n_roots = a2.shape[0]
        sig = np.empty(m, dtype=np.float64)
        jac = np.empty(m, dtype=np.float64)
        t_ref = (r * r) / D0
        inv_t_ref = 1.0 / t_ref
        dt_ref_dr = (2.0 * r) / D0
        d_inv_t_ref_dr = (-2.0 * D0) / (r * r * r)
        t_ref2_D0 = D0 * t_ref * t_ref
        t_ref3_D0 = t_ref2_D0 * t_ref
        for j in range(m):
            bj = b_f[j]
            if bj == 0.0:
                sig[j] = 1.0
                jac[j] = 0.0
                continue
            sdj = sd_f[j]
            bdj = bd_f[j]
            g2 = bj / ((bdj - sdj / 3.0) * sdj * sdj)
            bar_sd = sdj * inv_t_ref
            bar_bd = bdj * inv_t_ref
            bar_diff = bar_bd - bar_sd
            bd_plus_sd = bdj + sdj
            bd_minus_sd = bdj - sdj
            s = 0.0
            sd_sum = 0.0
            for k in range(n_roots):
                a2k = a2[k]
                e1 = math.exp(-a2k * bar_sd)
                e2 = math.exp(-a2k * bar_bd)
                ep = e1 * e2
                em = math.exp(-a2k * bar_diff)
                s += w[k] * (-2.0 + 2.0 * a2k * bar_sd + 2.0 * (e1 + e2) - ep - em)
                sd_sum += wa2[k] * (2.0 * sdj - 2.0 * (sdj * e1 + bdj * e2) + bd_plus_sd * ep + bd_minus_sd * em)
            mlnS_dr = (d_inv_t_ref_dr * sd_sum) * t_ref3_D0 * g2 + 3.0 * s * t_ref2_D0 * g2 * dt_ref_dr
            mlnS = s * t_ref3_D0 * g2
            sj = math.exp(-mlnS)
            sig[j] = sj
            jac[j] = -mlnS_dr * sj
        return sig, jac

    @nb.njit(cache=True, fastmath=False)
    def _sphere_signal_and_jac_moving_d0_nb(r, D0, b_f, bd_f, sd_f, a2, w, wa2):
        m = b_f.shape[0]
        n_roots = a2.shape[0]
        sig = np.empty(m, dtype=np.float64)
        jac_r = np.empty(m, dtype=np.float64)
        jac_d0 = np.empty(m, dtype=np.float64)
        r2 = r * r
        t_ref = r2 / D0
        inv_t_ref = 1.0 / t_ref
        dt_ref_dr = (2.0 * r) / D0
        d_inv_t_ref_dr = (-2.0 * D0) / (r2 * r)
        dt_ref_dd0 = -r2 / (D0 * D0)
        d_inv_t_ref_dd0 = 1.0 / r2
        t_ref2 = t_ref * t_ref
        t_ref3 = t_ref2 * t_ref
        t_ref2_D0 = D0 * t_ref2
        t_ref3_D0 = D0 * t_ref3
        for j in range(m):
            bj = b_f[j]
            if bj == 0.0:
                sig[j] = 1.0
                jac_r[j] = 0.0
                jac_d0[j] = 0.0
                continue
            sdj = sd_f[j]
            bdj = bd_f[j]
            g2 = bj / ((bdj - sdj / 3.0) * sdj * sdj)
            bar_sd = sdj * inv_t_ref
            bar_bd = bdj * inv_t_ref
            bar_diff = bar_bd - bar_sd
            bd_plus_sd = bdj + sdj
            bd_minus_sd = bdj - sdj
            s = 0.0
            sd_sum = 0.0
            for k in range(n_roots):
                a2k = a2[k]
                e1 = math.exp(-a2k * bar_sd)
                e2 = math.exp(-a2k * bar_bd)
                ep = e1 * e2
                em = math.exp(-a2k * bar_diff)
                s += w[k] * (-2.0 + 2.0 * a2k * bar_sd + 2.0 * (e1 + e2) - ep - em)
                sd_sum += wa2[k] * (2.0 * sdj - 2.0 * (sdj * e1 + bdj * e2) + bd_plus_sd * ep + bd_minus_sd * em)
            mlnS_dr = (d_inv_t_ref_dr * sd_sum) * t_ref3_D0 * g2 + 3.0 * s * t_ref2_D0 * g2 * dt_ref_dr
            mlnS_dd0 = (
                (d_inv_t_ref_dd0 * sd_sum) * t_ref3_D0 * g2 + s * g2 * t_ref3 + 3.0 * s * t_ref2_D0 * g2 * dt_ref_dd0
            )
            mlnS = s * t_ref3_D0 * g2
            sj = math.exp(-mlnS)
            sig[j] = sj
            jac_r[j] = -mlnS_dr * sj
            jac_d0[j] = -mlnS_dd0 * sj
        return sig, jac_r, jac_d0


def _prep_sphere_inputs(b, big_delta, small_delta):
    """Broadcast `(b, big_delta, small_delta)` to contiguous 1D float64 arrays."""
    is_scalar = np.isscalar(b) and np.isscalar(big_delta) and np.isscalar(small_delta)
    if (
        isinstance(b, np.ndarray)
        and isinstance(big_delta, np.ndarray)
        and b.ndim == 1
        and b.shape == big_delta.shape
        and b.dtype == np.float64
        and big_delta.dtype == np.float64
        and b.flags["C_CONTIGUOUS"]
        and big_delta.flags["C_CONTIGUOUS"]
    ):
        if np.isscalar(small_delta):
            sd_f = np.full(b.shape[0], float(small_delta), dtype=np.float64)
            return b, big_delta, sd_f, b.shape, False
        if (
            isinstance(small_delta, np.ndarray)
            and small_delta.shape == b.shape
            and small_delta.dtype == np.float64
            and small_delta.flags["C_CONTIGUOUS"]
        ):
            return b, big_delta, small_delta, b.shape, False
    b_a, bd_a, sd_a = np.broadcast_arrays(
        np.atleast_1d(np.asarray(b, dtype=np.float64)),
        np.atleast_1d(np.asarray(big_delta, dtype=np.float64)),
        np.atleast_1d(np.asarray(small_delta, dtype=np.float64)),
    )
    return (
        np.ascontiguousarray(b_a.ravel(), dtype=np.float64),
        np.ascontiguousarray(bd_a.ravel(), dtype=np.float64),
        np.ascontiguousarray(sd_a.ravel(), dtype=np.float64),
        b_a.shape,
        is_scalar,
    )


def sphere_murdaycotts(r, D0, b, big_delta, small_delta, use_numba=None):
    """
    Calculates diffusion attenuation, S/S0 = exp(-mlnS), inside a perfectly reflecting sphere of radius r, free
    diffusion coefficient D0, bvalue b (in ms/µm²), with pulse width small_delta and separation big_delta,
    according to Murday and Cotts, JCP 1968.

    Derived and optimized from (c) Dmitry Novikov, June 2021
    Quentin Uhl, July 2023

    :param r: The radius of the sphere (in microns)
    :param D0: The diffusion coefficient inside the sphere (in µm²/ms)
    :param b: The b-value (in ms/µm²)
    :param big_delta: The time of the second pulse (in ms)
    :param small_delta: The pulse width (in ms)
    :return signal: The normalized sphere diffusion signal S/S0
    """
    r_f, d0_f = float(r), float(D0)
    b_f, bd_f, sd_f, out_shape, is_scalar = _prep_sphere_inputs(b, big_delta, small_delta)
    nb_flag = HAS_NUMBA if use_numba is None else (bool(use_numba) and HAS_NUMBA)

    if nb_flag:
        sig = _sphere_signal_nb(r_f, d0_f, b_f, bd_f, sd_f, _SPHERE_ALPHA2, _SPHERE_W)
        return float(sig[0]) if is_scalar else sig.reshape(out_shape)

    t_ref = (r_f * r_f) / d0_f
    inv_t_ref = 1.0 / t_ref
    g2 = b_f / ((bd_f - sd_f / 3.0) * sd_f * sd_f)
    bar_sd = (sd_f * inv_t_ref)[:, None]
    bar_bd = (bd_f * inv_t_ref)[:, None]
    a2 = _SPHERE_ALPHA2[None, :]
    e1 = np.exp(-a2 * bar_sd)
    e2 = np.exp(-a2 * bar_bd)
    ep = e1 * e2
    em = np.exp(-a2 * (bar_bd - bar_sd))
    mlnS = np.sum(_SPHERE_W[None, :] * (-2.0 + 2.0 * a2 * bar_sd + 2.0 * (e1 + e2) - ep - em), axis=-1)
    sig = np.exp(-mlnS * d0_f * g2 * (t_ref**3))
    return float(sig[0]) if is_scalar else sig.reshape(out_shape)


def sphere_jacobian(r, D0, b, big_delta, small_delta, use_numba=None):
    """
    Compute Murday-Cotts sphere signal and its analytical derivative w.r.t. radius `r` in a single pass.

    (c) Quentin Uhl, July 2023

    :param r: The radius of the sphere (in microns)
    :param D0: The diffusion coefficient inside the sphere (in microns^2/ms)
    :param b: The b-value (in ms/µm²)
    :param big_delta: The time of the second pulse (in ms)
    :param small_delta: The pulse width (in ms)
    :return signal: The normalized sphere diffusion signal S/S0
    :return jacobian: The derivative d(signal)/dr
    """
    r_f, d0_f = float(r), float(D0)
    b_f, bd_f, sd_f, out_shape, is_scalar = _prep_sphere_inputs(b, big_delta, small_delta)
    nb_flag = HAS_NUMBA if use_numba is None else (bool(use_numba) and HAS_NUMBA)

    if nb_flag:
        sig, jac = _sphere_signal_and_jac_nb(r_f, d0_f, b_f, bd_f, sd_f, _SPHERE_ALPHA2, _SPHERE_W, _SPHERE_WA2)
        if is_scalar:
            return float(sig[0]), float(jac[0])
        return sig.reshape(out_shape), jac.reshape(out_shape)

    t_ref = (r_f * r_f) / d0_f
    inv_t_ref = 1.0 / t_ref
    dt_ref_dr = (2.0 * r_f) / d0_f
    d_inv_t_ref_dr = (-2.0 * d0_f) / (r_f**3)
    g2 = b_f / ((bd_f - sd_f / 3.0) * sd_f * sd_f)
    bar_sd = (sd_f * inv_t_ref)[:, None]
    bar_bd = (bd_f * inv_t_ref)[:, None]
    a2 = _SPHERE_ALPHA2[None, :]
    e1 = np.exp(-a2 * bar_sd)
    e2 = np.exp(-a2 * bar_bd)
    ep = e1 * e2
    em = np.exp(-a2 * (bar_bd - bar_sd))
    mlnS_sum = np.sum(_SPHERE_W[None, :] * (-2.0 + 2.0 * a2 * bar_sd + 2.0 * (e1 + e2) - ep - em), axis=-1)
    sd_col = sd_f[:, None]
    bd_col = bd_f[:, None]
    sd_sum = np.sum(
        _SPHERE_WA2[None, :]
        * (2.0 * sd_col - 2.0 * (sd_col * e1 + bd_col * e2) + (bd_col + sd_col) * ep + (bd_col - sd_col) * em),
        axis=-1,
    )
    pref = d0_f * g2 * (t_ref**3)
    mlnS_dr = (d_inv_t_ref_dr * sd_sum) * pref + 3.0 * mlnS_sum * d0_f * g2 * (t_ref**2) * dt_ref_dr
    sig = np.exp(-mlnS_sum * pref)
    jac = -mlnS_dr * sig
    if is_scalar:
        return float(sig[0]), float(jac[0])
    return sig.reshape(out_shape), jac.reshape(out_shape)


# PGSE First Pulse on a Sphere Compartment: Derivative of S_s,imper over S_s,imper
# dlog_sphere_signal_first_pulse
def dlog_sphere_signal_first_pulse(t, radius, Ds0, q, small_delta):
    # t, big_delta and small_delta in ms, r in microns, D0 in µm²/ms, b in ms/µm²
    # g = np.sqrt(b / (big_delta - small_delta/ 3)) / small_delta  # in 1/µm*ms
    g = q / small_delta  # in 1/µm*ms
    t_ref = radius**2 / Ds0
    bar_t = t / t_ref
    bar_t = np.expand_dims(bar_t, axis=-1)
    alpha = np.array(
        [
            [
                2.0815759778181,
                5.940369990572712,
                9.205840142936665,
                12.404445021901974,
                15.579236410387185,
                18.742645584774756,
                21.899696479492778,
                25.052825280992952,
                28.203361003952356,
                31.352091726564478,
                34.499514921366952,
                37.645960323086392,
                40.791655231271882,
                43.936761471419779,
                47.081397412154182,
                50.225651649183071,
                53.369591820490818,
                56.513270462198577,
                59.656729003527936,
                62.800000556519777,
            ]
        ]
    )
    q2Ds_total = np.divide(2, (alpha**4 * (alpha**2 - 2))) * (1 - np.exp(-(alpha**2) * bar_t))
    q2Ds_total = np.sum(q2Ds_total, axis=1)
    q2Ds_total = q2Ds_total * g**2 * Ds0 * t_ref**2
    return q2Ds_total


def jacobian_dlog_sphere_signal_first_pulse(t, radius, Ds0, q, small_delta):
    # t, big_delta and small_delta in ms, r in microns, D0 in µm²/ms, b in ms/µm²
    # g = np.sqrt(b / (big_delta - small_delta/ 3)) / small_delta  # in 1/µm*ms
    g = q / small_delta  # in 1/µm*ms
    t_ref = radius**2 / Ds0
    bar_t = t / t_ref
    bar_t = np.expand_dims(bar_t, axis=-1)
    # Compute the derivatives of the reference values
    dt_ref_dr = 2 * radius / Ds0
    d_inv_t_ref_dr = -2 * Ds0 / (radius**3)
    bar_t_dr = np.expand_dims(t * d_inv_t_ref_dr, axis=-1)
    # Spherical roots precomputed
    alpha = np.array(
        [
            [
                2.0815759778181,
                5.940369990572712,
                9.205840142936665,
                12.404445021901974,
                15.579236410387185,
                18.742645584774756,
                21.899696479492778,
                25.052825280992952,
                28.203361003952356,
                31.352091726564478,
                34.499514921366952,
                37.645960323086392,
                40.791655231271882,
                43.936761471419779,
                47.081397412154182,
                50.225651649183071,
                53.369591820490818,
                56.513270462198577,
                59.656729003527936,
                62.800000556519777,
            ]
        ]
    )
    q2Ds_sum = np.divide(2, (alpha**4 * (alpha**2 - 2))) * (1 - np.exp(-(alpha**2) * bar_t))
    q2Ds_sum = np.sum(q2Ds_sum, axis=1)
    der_q2Ds_radius_sum = np.divide(2, (alpha**2 * (alpha**2 - 2))) * bar_t_dr * np.exp(-(alpha**2) * bar_t)
    der_q2Ds_radius_sum = np.sum(der_q2Ds_radius_sum, axis=1)
    q2Ds_total = q2Ds_sum * g**2 * Ds0 * t_ref**2
    der_q2Ds_radius_total = der_q2Ds_radius_sum * g**2 * Ds0 * t_ref**2 + 2 * q2Ds_sum * g**2 * Ds0 * dt_ref_dr * t_ref
    return q2Ds_total, der_q2Ds_radius_total


# PGSE Second Pulse on a Sphere Compartment : Derivative of S_s,imper over S_s,imper
def dlog_sphere_signal_second_pulse(t, radius, Ds0, q, big_delta, small_delta):
    # t, big_delta and small_delta in ms, r in microns, D0 in µm²/ms, b in ms/µm²
    # g = np.sqrt(b / (big_delta - small_delta/ 3)) / small_delta  # in 1/µm*ms
    g = q / small_delta  # in 1/µm*ms
    t_ref = radius**2 / Ds0  # Compute t_ref
    bar_delta = small_delta / t_ref  # Compute bardelta
    bar_bigdelta = big_delta / t_ref  # Compute bar_bigdelta
    bar_t = t / t_ref
    if np.ndim(bar_t) != np.ndim(bar_bigdelta):
        bar_t = np.expand_dims(bar_t, axis=-1)
    alpha = np.array(
        [
            [
                2.0815759778181,
                5.940369990572712,
                9.205840142936665,
                12.404445021901974,
                15.579236410387185,
                18.742645584774756,
                21.899696479492778,
                25.052825280992952,
                28.203361003952356,
                31.352091726564478,
                34.499514921366952,
                37.645960323086392,
                40.791655231271882,
                43.936761471419779,
                47.081397412154182,
                50.225651649183071,
                53.369591820490818,
                56.513270462198577,
                59.656729003527936,
                62.800000556519777,
            ]
        ]
    )
    q2Ds_total = np.divide(2, (alpha**4 * (alpha**2 - 2))) * (
        1
        - np.exp(-(alpha**2) * (bar_t - bar_delta))
        + np.exp(-(alpha**2) * bar_t)
        - np.exp(-(alpha**2) * (bar_t - bar_bigdelta))
    )
    q2Ds_total = np.sum(q2Ds_total, axis=1)
    q2Ds_total = q2Ds_total * g**2 * Ds0 * t_ref**2
    return q2Ds_total


def jacobian_dlog_sphere_signal_second_pulse(t, radius, Ds0, q, big_delta, small_delta):
    # t, big_delta and small_delta in ms, r in microns, D0 in µm²/ms, b in ms/µm²
    # g = np.sqrt(b / (big_delta - small_delta/ 3)) / small_delta  # in 1/µm*ms
    g = q / small_delta  # in 1/µm*ms
    t_ref = radius**2 / Ds0  # Compute t_ref
    bar_delta = np.expand_dims(small_delta / t_ref, axis=-1)  # Compute bardelta (unitless)
    bar_bigdelta = np.expand_dims(big_delta / t_ref, axis=-1)  # Compute bar_bigdelta (unitless)
    bar_t = np.expand_dims(t / t_ref, axis=-1)
    # Compute the derivatives of the reference values
    dt_ref_dr = 2 * radius / Ds0
    d_inv_t_ref_dr = -2 * Ds0 / (radius**3)
    bardelta_dr = np.expand_dims(small_delta * d_inv_t_ref_dr, axis=-1)
    bar_bigdelta_dr = np.expand_dims(big_delta * d_inv_t_ref_dr, axis=-1)
    bar_t_dr = np.expand_dims(t * d_inv_t_ref_dr, axis=-1)
    # Spherical roots precomputed
    alpha = np.array(
        [
            [
                2.0815759778181,
                5.940369990572712,
                9.205840142936665,
                12.404445021901974,
                15.579236410387185,
                18.742645584774756,
                21.899696479492778,
                25.052825280992952,
                28.203361003952356,
                31.352091726564478,
                34.499514921366952,
                37.645960323086392,
                40.791655231271882,
                43.936761471419779,
                47.081397412154182,
                50.225651649183071,
                53.369591820490818,
                56.513270462198577,
                59.656729003527936,
                62.800000556519777,
            ]
        ]
    )
    q2Ds_sum = np.divide(2, (alpha**4 * (alpha**2 - 2))) * (
        1
        - np.exp(-(alpha**2) * (bar_t - bar_delta))
        + np.exp(-(alpha**2) * bar_t)
        - np.exp(-(alpha**2) * (bar_t - bar_bigdelta))
    )
    q2Ds_sum = np.sum(q2Ds_sum, axis=1)
    der_q2Ds_radius_sum = np.divide(2, (alpha**2 * (alpha**2 - 2))) * (
        (bar_t_dr - bardelta_dr) * np.exp(-(alpha**2) * (bar_t - bar_delta))
        - bar_t_dr * np.exp(-(alpha**2) * bar_t)
        + (bar_t_dr - bar_bigdelta_dr) * np.exp(-(alpha**2) * (bar_t - bar_bigdelta))
    )
    der_q2Ds_radius_sum = np.sum(der_q2Ds_radius_sum, axis=1)
    q2Ds_total = q2Ds_sum * g**2 * Ds0 * t_ref**2
    der_q2Ds_radius_total = der_q2Ds_radius_sum * g**2 * Ds0 * t_ref**2 + 2 * q2Ds_sum * g**2 * Ds0 * dt_ref_dr * t_ref
    return q2Ds_total, der_q2Ds_radius_total


########################################################################################################################
# If you allow Ds0 to vary with the radius, you need to add the following functions
########################################################################################################################


def moving_d0_sphere_jacobian(r, D0, b, big_delta, small_delta, use_numba=None):
    """
    Compute Murday-Cotts sphere signal and its analytical derivatives w.r.t. `(r, D0)` in a single pass.

    (c) Quentin Uhl, July 2023

    :param r: The radius of the sphere (in microns)
    :param D0: The diffusion coefficient inside the sphere (in microns^2/ms)
    :param b: The b-value (in ms/µm²)
    :param big_delta: The time of the second pulse (in ms)
    :param small_delta: The pulse width (in ms)
    :return signal: The normalized sphere diffusion signal S/S0
    :return jacobian_dr: The derivative d(signal)/dr
    :return jacobian_dd0: The derivative d(signal)/dD0
    """
    r_f, d0_f = float(r), float(D0)
    b_f, bd_f, sd_f, out_shape, is_scalar = _prep_sphere_inputs(b, big_delta, small_delta)
    nb_flag = HAS_NUMBA if use_numba is None else (bool(use_numba) and HAS_NUMBA)

    if nb_flag:
        sig, jr, jd0 = _sphere_signal_and_jac_moving_d0_nb(
            r_f, d0_f, b_f, bd_f, sd_f, _SPHERE_ALPHA2, _SPHERE_W, _SPHERE_WA2
        )
        if is_scalar:
            return float(sig[0]), float(jr[0]), float(jd0[0])
        return sig.reshape(out_shape), jr.reshape(out_shape), jd0.reshape(out_shape)

    r2 = r_f * r_f
    t_ref = r2 / d0_f
    inv_t_ref = 1.0 / t_ref
    dt_ref_dr = (2.0 * r_f) / d0_f
    d_inv_t_ref_dr = (-2.0 * d0_f) / (r2 * r_f)
    dt_ref_dd0 = -r2 / (d0_f * d0_f)
    d_inv_t_ref_dd0 = 1.0 / r2

    g2 = b_f / ((bd_f - sd_f / 3.0) * sd_f * sd_f)
    bar_sd = (sd_f * inv_t_ref)[:, None]
    bar_bd = (bd_f * inv_t_ref)[:, None]
    a2 = _SPHERE_ALPHA2[None, :]
    e1 = np.exp(-a2 * bar_sd)
    e2 = np.exp(-a2 * bar_bd)
    ep = e1 * e2
    em = np.exp(-a2 * (bar_bd - bar_sd))

    mlnS_sum = np.sum(_SPHERE_W[None, :] * (-2.0 + 2.0 * a2 * bar_sd + 2.0 * (e1 + e2) - ep - em), axis=-1)
    sd_col = sd_f[:, None]
    bd_col = bd_f[:, None]
    sd_sum = np.sum(
        _SPHERE_WA2[None, :]
        * (2.0 * sd_col - 2.0 * (sd_col * e1 + bd_col * e2) + (bd_col + sd_col) * ep + (bd_col - sd_col) * em),
        axis=-1,
    )
    t_ref2 = t_ref * t_ref
    t_ref3 = t_ref2 * t_ref
    pref = d0_f * g2 * t_ref3
    mlnS_dr = (d_inv_t_ref_dr * sd_sum) * pref + 3.0 * mlnS_sum * d0_f * g2 * t_ref2 * dt_ref_dr
    mlnS_dd0 = (
        (d_inv_t_ref_dd0 * sd_sum) * pref + mlnS_sum * g2 * t_ref3 + 3.0 * mlnS_sum * d0_f * g2 * t_ref2 * dt_ref_dd0
    )
    sig = np.exp(-mlnS_sum * pref)
    jr = -mlnS_dr * sig
    jd0 = -mlnS_dd0 * sig
    if is_scalar:
        return float(sig[0]), float(jr[0]), float(jd0[0])
    return sig.reshape(out_shape), jr.reshape(out_shape), jd0.reshape(out_shape)


def moving_ds0_jacobian_dlog_sphere_signal_first_pulse(t, radius, Ds0, q, small_delta):
    # t, big_delta and small_delta in ms, r in microns, D0 in µm²/ms, b in ms/µm²
    # g = np.sqrt(b / (big_delta - small_delta/ 3)) / small_delta  # in 1/µm*ms
    g = q / small_delta  # in 1/µm*ms
    t_ref = radius**2 / Ds0
    bar_t = t / t_ref
    bar_t = np.expand_dims(bar_t, axis=-1)
    # Compute the derivatives of the reference values
    dt_ref_dr = 2 * radius / Ds0
    d_inv_t_ref_dr = -2 * Ds0 / (radius**3)
    bar_t_dr = np.expand_dims(t * d_inv_t_ref_dr, axis=-1)

    dt_ref_dds0 = -(radius**2) / Ds0**2
    d_inv_t_ref_dds0 = 1 / radius**2
    bar_t_dds0 = np.expand_dims(t * d_inv_t_ref_dds0, axis=-1)
    # Spherical roots precomputed
    alpha = np.array(
        [
            [
                2.0815759778181,
                5.940369990572712,
                9.205840142936665,
                12.404445021901974,
                15.579236410387185,
                18.742645584774756,
                21.899696479492778,
                25.052825280992952,
                28.203361003952356,
                31.352091726564478,
                34.499514921366952,
                37.645960323086392,
                40.791655231271882,
                43.936761471419779,
                47.081397412154182,
                50.225651649183071,
                53.369591820490818,
                56.513270462198577,
                59.656729003527936,
                62.800000556519777,
            ]
        ]
    )
    q2Ds_sum = np.divide(2, (alpha**4 * (alpha**2 - 2))) * (1 - np.exp(-(alpha**2) * bar_t))
    q2Ds_sum = np.sum(q2Ds_sum, axis=1)

    der_q2Ds_radius_sum = np.divide(2, (alpha**2 * (alpha**2 - 2))) * bar_t_dr * np.exp(-(alpha**2) * bar_t)
    der_q2Ds_radius_sum = np.sum(der_q2Ds_radius_sum, axis=1)

    der_q2Ds_ds0_sum = np.divide(2, (alpha**2 * (alpha**2 - 2))) * bar_t_dds0 * np.exp(-(alpha**2) * bar_t)
    der_q2Ds_ds0_sum = np.sum(der_q2Ds_ds0_sum, axis=1)

    q2Ds_total = q2Ds_sum * g**2 * Ds0 * t_ref**2
    der_q2Ds_radius_total = der_q2Ds_radius_sum * g**2 * Ds0 * t_ref**2 + 2 * q2Ds_sum * g**2 * Ds0 * dt_ref_dr * t_ref
    der_q2Ds_ds0_total = (
        der_q2Ds_ds0_sum * g**2 * Ds0 * t_ref**2
        + q2Ds_sum * g**2 * t_ref**2
        + 2 * q2Ds_sum * g**2 * Ds0 * t_ref * dt_ref_dds0
    )
    return q2Ds_total, der_q2Ds_radius_total, der_q2Ds_ds0_total


def moving_ds0_jacobian_dlog_sphere_signal_second_pulse(t, radius, Ds0, q, big_delta, small_delta):
    # t, big_delta and small_delta in ms, r in microns, D0 in µm²/ms, b in ms/µm²
    # g = np.sqrt(b / (big_delta - small_delta/ 3)) / small_delta  # in 1/µm*ms
    g = q / small_delta  # in 1/µm*ms
    t_ref = radius**2 / Ds0  # Compute t_ref
    bar_delta = np.expand_dims(small_delta / t_ref, axis=-1)  # Compute bardelta (unitless)
    bar_bigdelta = np.expand_dims(big_delta / t_ref, axis=-1)  # Compute bar_bigdelta (unitless)
    bar_t = np.expand_dims(t / t_ref, axis=-1)
    # Compute the derivatives of the reference values
    dt_ref_dr = 2 * radius / Ds0
    d_inv_t_ref_dr = -2 * Ds0 / (radius**3)
    bardelta_dr = np.expand_dims(small_delta * d_inv_t_ref_dr, axis=-1)
    bar_bigdelta_dr = np.expand_dims(big_delta * d_inv_t_ref_dr, axis=-1)
    bar_t_dr = np.expand_dims(t * d_inv_t_ref_dr, axis=-1)

    dt_ref_dds0 = -(radius**2) / Ds0**2
    d_inv_t_ref_dds0 = 1 / radius**2
    bardelta_dds0 = np.expand_dims(small_delta * d_inv_t_ref_dds0, axis=-1)
    bar_bigdelta_dds0 = np.expand_dims(big_delta * d_inv_t_ref_dds0, axis=-1)
    bar_t_dds0 = np.expand_dims(t * d_inv_t_ref_dds0, axis=-1)
    # Spherical roots precomputed
    alpha = np.array(
        [
            [
                2.0815759778181,
                5.940369990572712,
                9.205840142936665,
                12.404445021901974,
                15.579236410387185,
                18.742645584774756,
                21.899696479492778,
                25.052825280992952,
                28.203361003952356,
                31.352091726564478,
                34.499514921366952,
                37.645960323086392,
                40.791655231271882,
                43.936761471419779,
                47.081397412154182,
                50.225651649183071,
                53.369591820490818,
                56.513270462198577,
                59.656729003527936,
                62.800000556519777,
            ]
        ]
    )
    q2Ds_sum = np.divide(2, (alpha**4 * (alpha**2 - 2))) * (
        1
        - np.exp(-(alpha**2) * (bar_t - bar_delta))
        + np.exp(-(alpha**2) * bar_t)
        - np.exp(-(alpha**2) * (bar_t - bar_bigdelta))
    )
    q2Ds_sum = np.sum(q2Ds_sum, axis=1)

    der_q2Ds_radius_sum = np.divide(2, (alpha**2 * (alpha**2 - 2))) * (
        (bar_t_dr - bardelta_dr) * np.exp(-(alpha**2) * (bar_t - bar_delta))
        - bar_t_dr * np.exp(-(alpha**2) * bar_t)
        + (bar_t_dr - bar_bigdelta_dr) * np.exp(-(alpha**2) * (bar_t - bar_bigdelta))
    )
    der_q2Ds_radius_sum = np.sum(der_q2Ds_radius_sum, axis=1)

    der_q2Ds_ds0_sum = np.divide(2, (alpha**2 * (alpha**2 - 2))) * (
        (bar_t_dds0 - bardelta_dds0) * np.exp(-(alpha**2) * (bar_t - bar_delta))
        - bar_t_dds0 * np.exp(-(alpha**2) * bar_t)
        + (bar_t_dds0 - bar_bigdelta_dds0) * np.exp(-(alpha**2) * (bar_t - bar_bigdelta))
    )
    der_q2Ds_ds0_sum = np.sum(der_q2Ds_ds0_sum, axis=1)

    q2Ds_total = q2Ds_sum * g**2 * Ds0 * t_ref**2
    der_q2Ds_radius_total = der_q2Ds_radius_sum * g**2 * Ds0 * t_ref**2 + 2 * q2Ds_sum * g**2 * Ds0 * dt_ref_dr * t_ref
    der_q2Ds_ds0_total = (
        der_q2Ds_ds0_sum * g**2 * Ds0 * t_ref**2
        + q2Ds_sum * g**2 * t_ref**2
        + 2 * q2Ds_sum * g**2 * Ds0 * t_ref * dt_ref_dds0
    )
    return q2Ds_total, der_q2Ds_radius_total, der_q2Ds_ds0_total
