"""
Apache-2.0 license

Copyright (c) 2023-2026 Quentin Uhl, Ileana O. Jelescu

Please cite:
"Neurite Exchange Imaging (NEXI): A minimal model of diffusion in gray matter with inter-compartment water exchange"
Ileana O. Jelescu, Alexandre de Skowronski, Françoise Geffroy, Marco Palombo, Dmitry S. Novikov
NeuroImage (2022).
https://doi.org/10.1016/j.neuroimage.2022.119277

"Quantifying human gray matter microstructure using neurite exchange imaging (NEXI) and 300 mT/m gradients"
Quentin Uhl, Tommaso Pavan, Malwina Molendowska, Derek K. Jones, Marco Palombo, Ileana Ozana Jelescu
Imaging Neuroscience (2024) 2: 1-19.
https://doi.org/10.1162/imag_a_00104

---

Exact accelerated NEXI (narrow-pulse Karger) and NEXI-Dot forward and Jacobian kernels.

Replaces adaptive Python `scipy.integrate.quad_vec` over x in [0, 1] with fixed 32-point
Gauss-Legendre quadrature (max |dS| < 1e-15 and max |dJ| < 1e-14 vs quad_vec up to
b = 25 ms/um^2 and t_ex in [0.3, 500] ms), with optional Numba JIT acceleration and a
mathematically identical vectorized pure-NumPy fallback.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

nb: Any = None
try:
    import numba as _numba

    nb = _numba
    HAS_NUMBA = True
except ImportError:  # pragma: no cover - tested via use_numba=False
    HAS_NUMBA = False


@lru_cache(maxsize=8)
def _gl_01(n_gl: int = 32):
    """Gauss-Legendre nodes x and weights w on [0, 1]."""
    x_raw, w_raw = leggauss(n_gl)
    x = np.ascontiguousarray(0.5 * (x_raw + 1.0), dtype=np.float64)
    w = np.ascontiguousarray(0.5 * w_raw, dtype=np.float64)
    return x, w


# --------------------------------------------------------------------------- Pure-NumPy kernels
def _nexi_signal_np(tex, Di, De, Dp, f, b_flat, t_flat, x2_gl, w_gl):
    if tex == 0.0:
        return np.ones_like(b_flat, dtype=np.float64)
    # Broadcast shapes: (n_gl, M)
    D1 = (Di * x2_gl[:, None]) * b_flat[None, :]
    D2 = (Dp + (De - Dp) * x2_gl[:, None]) * b_flat[None, :]
    r = t_flat[None, :] / tex
    diff = r * (1.0 - 2.0 * f) + D1 - D2
    discr_12 = np.sqrt(diff * diff + 4.0 * r * r * f * (1.0 - f))
    half_sum = 0.5 * (r + D1 + D2)
    lp = half_sum + 0.5 * discr_12
    lm = half_sum - 0.5 * discr_12
    pp = (f * D1 + (1.0 - f) * D2 - lm) / discr_12
    pm = 1.0 - pp
    m_vals = pp * np.exp(-lp) + pm * np.exp(-lm)
    return np.sum(w_gl[:, None] * m_vals, axis=0)


def _nexi_signal_and_jac_np(tex, Di, De, Dp, f, b_flat, t_flat, x2_gl, w_gl):
    M_len = b_flat.shape[0]
    if tex == 0.0:
        s = np.ones(M_len, dtype=np.float64)
        j = np.empty((M_len, 4), dtype=np.float64)
        j[:, 0] = -(f * Di * b_flat / 3.0 + (1.0 - f) * Dp * b_flat) / t_flat
        j[:, 1] = -b_flat * f / 3.0
        j[:, 2] = -b_flat * (1.0 - f)
        j[:, 3] = b_flat * (De - Di / 3.0)
        return s, j

    x2 = x2_gl[:, None]
    b = b_flat[None, :]
    t = t_flat[None, :]

    D1 = Di * b * x2
    D2 = Dp * b + (De - Dp) * b * x2
    inv_tex = 1.0 / tex
    r = t * inv_tex
    a = r * (1.0 - 2.0 * f) + D1 - D2
    discr = a * a + 4.0 * r * r * f * (1.0 - f)
    discr_12 = np.sqrt(discr)
    inv_d12 = 1.0 / discr_12
    inv_2d32 = 0.5 / (discr * discr_12)

    half_sum = 0.5 * (r + D1 + D2)
    lp = half_sum + 0.5 * discr_12
    lm = half_sum - 0.5 * discr_12
    num_p = f * D1 + (1.0 - f) * D2 - lm
    pp = num_p * inv_d12
    pm = 1.0 - pp
    exp_lp = np.exp(-lp)
    exp_lm = np.exp(-lm)

    w = w_gl[:, None]
    s = np.sum(w * (pp * exp_lp + pm * exp_lm), axis=0)

    # Derivatives w.r.t. tex
    r_tex = -r * inv_tex
    discr_tex = 2.0 * a * (1.0 - 2.0 * f) * r_tex + 8.0 * r * r_tex * f * (1.0 - f)
    lp_tex = 0.5 * r_tex + 0.25 * discr_tex * inv_d12
    lm_tex = 0.5 * r_tex - 0.25 * discr_tex * inv_d12
    pp_tex = -lm_tex * inv_d12 - num_p * discr_tex * inv_2d32

    # Derivatives w.r.t. Di
    d1_di = b * x2
    discr_di = 2.0 * d1_di * a
    lp_di = 0.5 * d1_di + 0.25 * discr_di * inv_d12
    lm_di = 0.5 * d1_di - 0.25 * discr_di * inv_d12
    pp_di = (f * d1_di - lm_di) * inv_d12 - num_p * discr_di * inv_2d32

    # Derivatives w.r.t. De (isotropic extra-cellular: De == Dp -> dD2/dDe = b)
    d2_de = b
    discr_de = -2.0 * d2_de * a
    lp_de = 0.5 * d2_de + 0.25 * discr_de * inv_d12
    lm_de = 0.5 * d2_de - 0.25 * discr_de * inv_d12
    pp_de = ((1.0 - f) * d2_de - lm_de) * inv_d12 - num_p * discr_de * inv_2d32

    # Derivatives w.r.t. f
    discr_f = -4.0 * r * (D1 - D2)
    lp_f = 0.25 * discr_f * inv_d12
    lm_f = -lp_f
    pp_f = (D1 - D2 - lm_f) * inv_d12 - num_p * discr_f * inv_2d32

    j = np.empty((M_len, 4), dtype=np.float64)
    j[:, 0] = np.sum(w * ((pp_tex - pp * lp_tex) * exp_lp + (-pp_tex - pm * lm_tex) * exp_lm), axis=0)
    j[:, 1] = np.sum(w * ((pp_di - pp * lp_di) * exp_lp + (-pp_di - pm * lm_di) * exp_lm), axis=0)
    j[:, 2] = np.sum(w * ((pp_de - pp * lp_de) * exp_lp + (-pp_de - pm * lm_de) * exp_lm), axis=0)
    j[:, 3] = np.sum(w * ((pp_f - pp * lp_f) * exp_lp + (-pp_f - pm * lm_f) * exp_lm), axis=0)
    return s, j


def _nexi_signal_batch_np(params, b_flat, t_flat, x2_gl, w_gl):
    P = params.shape[0]
    M_len = b_flat.shape[0]
    out = np.empty((P, M_len), dtype=np.float64)
    # Chunk over P to stay L2-cache-friendly
    chunk = 512
    b_row = b_flat[None, None, :]  # (1, 1, M)
    t_row = t_flat[None, None, :]
    x2_col = x2_gl[None, :, None]  # (1, K, 1)
    w_col = w_gl[None, :, None]
    for p0 in range(0, P, chunk):
        p1 = min(p0 + chunk, P)
        tex = params[p0:p1, 0][:, None, None]
        Di = params[p0:p1, 1][:, None, None]
        De = params[p0:p1, 2][:, None, None]
        f = params[p0:p1, 3][:, None, None]

        safe_tex = np.where(tex == 0.0, 1.0, tex)
        D1 = Di * b_row * x2_col
        D2 = De * b_row
        r = t_row / safe_tex
        diff = r * (1.0 - 2.0 * f) + D1 - D2
        discr_12 = np.sqrt(diff * diff + 4.0 * r * r * f * (1.0 - f))
        half_sum = 0.5 * (r + D1 + D2)
        lp = half_sum + 0.5 * discr_12
        lm = half_sum - 0.5 * discr_12
        pp = (f * D1 + (1.0 - f) * D2 - lm) / discr_12
        pm = 1.0 - pp
        res = np.sum(w_col * (pp * np.exp(-lp) + pm * np.exp(-lm)), axis=1)
        zero_mask = params[p0:p1, 0] == 0.0
        if np.any(zero_mask):
            res[zero_mask] = 1.0
        out[p0:p1] = res
    return out


# --------------------------------------------------------------------------- Numba JIT kernels
if HAS_NUMBA:

    @nb.njit(cache=True, fastmath=False)
    def _nexi_signal_nb(tex, Di, De, Dp, f, b_flat, t_flat, x2_gl, w_gl):
        M_len = b_flat.shape[0]
        K = x2_gl.shape[0]
        out = np.empty(M_len, dtype=np.float64)
        if tex == 0.0:
            for m in range(M_len):
                out[m] = 1.0
            return out
        inv_tex = 1.0 / tex
        one_m_f = 1.0 - f
        one_m_2f = 1.0 - 2.0 * f
        four_f_1mf = 4.0 * f * one_m_f
        De_m_Dp = De - Dp
        for m in range(M_len):
            bm = b_flat[m]
            r = t_flat[m] * inv_tex
            r_1m2f = r * one_m_2f
            c_discr = four_f_1mf * r * r
            acc = 0.0
            for k in range(K):
                x2 = x2_gl[k]
                D1 = Di * bm * x2
                D2 = (Dp + De_m_Dp * x2) * bm
                a = r_1m2f + D1 - D2
                discr_12 = np.sqrt(a * a + c_discr)
                half_sum = 0.5 * (r + D1 + D2)
                lp = half_sum + 0.5 * discr_12
                lm = half_sum - 0.5 * discr_12
                pp = (f * D1 + one_m_f * D2 - lm) / discr_12
                pm = 1.0 - pp
                acc += w_gl[k] * (pp * np.exp(-lp) + pm * np.exp(-lm))
            out[m] = acc
        return out

    @nb.njit(cache=True, fastmath=False)
    def _nexi_signal_and_jac_nb(tex, Di, De, Dp, f, b_flat, t_flat, x2_gl, w_gl):
        M_len = b_flat.shape[0]
        K = x2_gl.shape[0]
        s_out = np.empty(M_len, dtype=np.float64)
        j_out = np.empty((M_len, 4), dtype=np.float64)
        if tex == 0.0:
            for m in range(M_len):
                bm = b_flat[m]
                s_out[m] = 1.0
                j_out[m, 0] = -(f * Di * bm / 3.0 + (1.0 - f) * Dp * bm) / t_flat[m]
                j_out[m, 1] = -bm * f / 3.0
                j_out[m, 2] = -bm * (1.0 - f)
                j_out[m, 3] = bm * (De - Di / 3.0)
            return s_out, j_out

        inv_tex = 1.0 / tex
        one_m_f = 1.0 - f
        one_m_2f = 1.0 - 2.0 * f
        four_f_1mf = 4.0 * f * one_m_f
        eight_f_1mf = 8.0 * f * one_m_f
        De_m_Dp = De - Dp
        for m in range(M_len):
            bm = b_flat[m]
            r = t_flat[m] * inv_tex
            r_tex = -r * inv_tex
            r_1m2f = r * one_m_2f
            c_discr = four_f_1mf * r * r
            c_tex2 = eight_f_1mf * r * r_tex
            acc_s = 0.0
            acc_0 = 0.0
            acc_1 = 0.0
            acc_2 = 0.0
            acc_3 = 0.0
            for k in range(K):
                x2 = x2_gl[k]
                wk = w_gl[k]
                d1_di = bm * x2
                D1 = Di * d1_di
                D2 = (Dp + De_m_Dp * x2) * bm
                a = r_1m2f + D1 - D2
                discr = a * a + c_discr
                discr_12 = np.sqrt(discr)
                inv_d12 = 1.0 / discr_12
                inv_2d32 = 0.5 / (discr * discr_12)

                half_sum = 0.5 * (r + D1 + D2)
                lp = half_sum + 0.5 * discr_12
                lm = half_sum - 0.5 * discr_12
                num_p = f * D1 + one_m_f * D2 - lm
                pp = num_p * inv_d12
                pm = 1.0 - pp
                exp_lp = np.exp(-lp)
                exp_lm = np.exp(-lm)

                acc_s += wk * (pp * exp_lp + pm * exp_lm)

                # tex
                discr_tex = 2.0 * a * one_m_2f * r_tex + c_tex2
                lp_tex = 0.5 * r_tex + 0.25 * discr_tex * inv_d12
                lm_tex = 0.5 * r_tex - 0.25 * discr_tex * inv_d12
                pp_tex = -lm_tex * inv_d12 - num_p * discr_tex * inv_2d32
                acc_0 += wk * ((pp_tex - pp * lp_tex) * exp_lp + (-pp_tex - pm * lm_tex) * exp_lm)

                # Di
                discr_di = 2.0 * d1_di * a
                lp_di = 0.5 * d1_di + 0.25 * discr_di * inv_d12
                lm_di = 0.5 * d1_di - 0.25 * discr_di * inv_d12
                pp_di = (f * d1_di - lm_di) * inv_d12 - num_p * discr_di * inv_2d32
                acc_1 += wk * ((pp_di - pp * lp_di) * exp_lp + (-pp_di - pm * lm_di) * exp_lm)

                # De
                discr_de = -2.0 * bm * a
                lp_de = 0.5 * bm + 0.25 * discr_de * inv_d12
                lm_de = 0.5 * bm - 0.25 * discr_de * inv_d12
                pp_de = (one_m_f * bm - lm_de) * inv_d12 - num_p * discr_de * inv_2d32
                acc_2 += wk * ((pp_de - pp * lp_de) * exp_lp + (-pp_de - pm * lm_de) * exp_lm)

                # f
                discr_f = -4.0 * r * (D1 - D2)
                lp_f = 0.25 * discr_f * inv_d12
                lm_f = -lp_f
                pp_f = (D1 - D2 - lm_f) * inv_d12 - num_p * discr_f * inv_2d32
                acc_3 += wk * ((pp_f - pp * lp_f) * exp_lp + (-pp_f - pm * lm_f) * exp_lm)

            s_out[m] = acc_s
            j_out[m, 0] = acc_0
            j_out[m, 1] = acc_1
            j_out[m, 2] = acc_2
            j_out[m, 3] = acc_3
        return s_out, j_out

    @nb.njit(parallel=True, cache=True, fastmath=False)
    def _nexi_signal_batch_nb(params, b_flat, t_flat, x2_gl, w_gl):
        P = params.shape[0]
        M_len = b_flat.shape[0]
        out = np.empty((P, M_len), dtype=np.float64)
        for p in nb.prange(P):
            De = params[p, 2]
            res = _nexi_signal_nb(params[p, 0], params[p, 1], De, De, params[p, 3], b_flat, t_flat, x2_gl, w_gl)
            for m in range(M_len):
                out[p, m] = res[m]
        return out


# --------------------------------------------------------------------------- Public Python API
def nexi_fast_signal(tex, Di, De, Dp, f, b, t, n_gl=32, use_numba=None):
    """Compute the exact accelerated NEXI signal via 32-point Gauss-Legendre quadrature.

    Matches `scipy.integrate.quad_vec(..., epsabs=1e-14)` to machine precision (`< 1e-15`)
    even at high b-values (up to `b = 25 ms/µm²`).

    Parameters
    ----------
    tex : float
        Inter-compartment exchange time in ms.
    Di : float
        Intra-neurite diffusivity in µm²/ms.
    De : float
        Extra-cellular parallel diffusivity in µm²/ms.
    Dp : float
        Extra-cellular perpendicular diffusivity in µm²/ms (equal to `De` for isotropic extra-cellular space).
    f : float
        Intra-neurite signal fraction in [0, 1].
    b : float or ndarray
        Diffusion b-values in ms/µm².
    t : float or ndarray
        Diffusion times `td` in ms.
    n_gl : int, optional
        Number of Gauss-Legendre quadrature nodes on [0, 1]. Default is 32.
    use_numba : bool or None, optional
        Force Numba (`True`), force pure NumPy (`False`), or auto-detect (`None`).

    Returns
    -------
    signal : float or ndarray
        Powder-averaged NEXI signal matching the broadcasted shape of `(b, t)`.
    """
    is_scalar = np.isscalar(b) and np.isscalar(t)
    bs, ts = np.broadcast_arrays(
        np.atleast_1d(np.asarray(b, dtype=np.float64)),
        np.atleast_1d(np.asarray(t, dtype=np.float64)),
    )
    out_shape = bs.shape
    b_flat = np.ascontiguousarray(bs.ravel(), dtype=np.float64)
    t_flat = np.ascontiguousarray(ts.ravel(), dtype=np.float64)
    x_gl, w_gl = _gl_01(n_gl)
    x2_gl = np.ascontiguousarray(x_gl * x_gl, dtype=np.float64)
    nb_flag = HAS_NUMBA if use_numba is None else (bool(use_numba) and HAS_NUMBA)

    if nb_flag:
        s = _nexi_signal_nb(float(tex), float(Di), float(De), float(Dp), float(f), b_flat, t_flat, x2_gl, w_gl)
    else:
        s = _nexi_signal_np(float(tex), float(Di), float(De), float(Dp), float(f), b_flat, t_flat, x2_gl, w_gl)
    return float(s[0]) if is_scalar else s.reshape(out_shape)


def nexi_fast_signal_and_jacobian(tex, Di, De, Dp, f, b, t, n_gl=32, use_numba=None):
    """Compute the exact accelerated NEXI signal and analytical Jacobian via 32-point Gauss-Legendre.

    Parameters
    ----------
    tex : float
        Inter-compartment exchange time in ms.
    Di : float
        Intra-neurite diffusivity in µm²/ms.
    De : float
        Extra-cellular diffusivity in µm²/ms.
    Dp : float
        Extra-cellular perpendicular diffusivity in µm²/ms.
    f : float
        Intra-neurite signal fraction in [0, 1].
    b : float or ndarray
        Diffusion b-values in ms/µm².
    t : float or ndarray
        Diffusion times `td` in ms.
    n_gl : int, optional
        Number of Gauss-Legendre quadrature nodes on [0, 1]. Default is 32.
    use_numba : bool or None, optional
        Force Numba (`True`), force pure NumPy (`False`), or auto-detect (`None`).

    Returns
    -------
    signal : float or ndarray
        Powder-averaged NEXI signal.
    jacobian : ndarray
        Partial derivatives w.r.t. `[tex, Di, De, f]` with trailing axis of length 4.
    """
    is_scalar = np.isscalar(b) and np.isscalar(t)
    bs, ts = np.broadcast_arrays(
        np.atleast_1d(np.asarray(b, dtype=np.float64)),
        np.atleast_1d(np.asarray(t, dtype=np.float64)),
    )
    out_shape = bs.shape
    b_flat = np.ascontiguousarray(bs.ravel(), dtype=np.float64)
    t_flat = np.ascontiguousarray(ts.ravel(), dtype=np.float64)
    x_gl, w_gl = _gl_01(n_gl)
    x2_gl = np.ascontiguousarray(x_gl * x_gl, dtype=np.float64)
    nb_flag = HAS_NUMBA if use_numba is None else (bool(use_numba) and HAS_NUMBA)

    if nb_flag:
        s, j = _nexi_signal_and_jac_nb(
            float(tex), float(Di), float(De), float(Dp), float(f), b_flat, t_flat, x2_gl, w_gl
        )
    else:
        s, j = _nexi_signal_and_jac_np(
            float(tex), float(Di), float(De), float(Dp), float(f), b_flat, t_flat, x2_gl, w_gl
        )
    if is_scalar:
        return float(s[0]), j[0]
    return s.reshape(out_shape), j.reshape(out_shape + (4,))


def nexi_fast_batch(params, b, t, n_gl=32, use_numba=None):
    """Batched exact NEXI evaluation for grid-search dictionary generation.

    Parameters
    ----------
    params : ndarray, shape (P, 4)
        Parameter combinations ordered as `[tex, Di, De, f]`.
    b : float or ndarray
        Diffusion b-values in ms/µm².
    t : float or ndarray
        Diffusion times `td` in ms.
    n_gl : int, optional
        Number of Gauss-Legendre quadrature nodes on [0, 1]. Default is 32.
    use_numba : bool or None, optional
        Force Numba (`True`), force pure NumPy (`False`), or auto-detect (`None`).

    Returns
    -------
    signals : ndarray, shape (P, *b.shape)
        Predicted powder-averaged NEXI signals for all `P` parameter combinations.
    """
    params = np.ascontiguousarray(params, dtype=np.float64)
    bs, ts = np.broadcast_arrays(
        np.atleast_1d(np.asarray(b, dtype=np.float64)),
        np.atleast_1d(np.asarray(t, dtype=np.float64)),
    )
    out_shape = bs.shape
    b_flat = np.ascontiguousarray(bs.ravel(), dtype=np.float64)
    t_flat = np.ascontiguousarray(ts.ravel(), dtype=np.float64)
    x_gl, w_gl = _gl_01(n_gl)
    x2_gl = np.ascontiguousarray(x_gl * x_gl, dtype=np.float64)
    nb_flag = HAS_NUMBA if use_numba is None else (bool(use_numba) and HAS_NUMBA)

    if nb_flag:
        res = _nexi_signal_batch_nb(params, b_flat, t_flat, x2_gl, w_gl)
    else:
        res = _nexi_signal_batch_np(params, b_flat, t_flat, x2_gl, w_gl)
    return res.reshape((params.shape[0],) + out_shape)


def nexi_dot_fast_signal(tex, Di, De, Dp, f, f_dot, b, t, n_gl=32, use_numba=None):
    """Exact accelerated NEXI-Dot signal via 32-point Gauss-Legendre quadrature."""
    if tex == 0.0:
        return np.ones_like(np.asarray(b, dtype=np.float64)) if not np.isscalar(b) else 1.0
    s_nexi = nexi_fast_signal(tex, Di, De, Dp, f, b, t, n_gl=n_gl, use_numba=use_numba)
    return (1.0 - f_dot) * s_nexi + f_dot


def nexi_dot_fast_signal_and_jacobian(tex, Di, De, Dp, f, f_dot, b, t, n_gl=32, use_numba=None):
    """Exact accelerated NEXI-Dot signal and analytical Jacobian w.r.t. [tex, Di, De, f, f_dot]."""
    s_nexi, j_nexi = nexi_fast_signal_and_jacobian(tex, Di, De, Dp, f, b, t, n_gl=n_gl, use_numba=use_numba)
    if tex == 0.0:
        s_dot = s_nexi
        j_dot = np.empty(j_nexi.shape[:-1] + (5,), dtype=np.float64)
        j_dot[..., :4] = (1.0 - f_dot) * j_nexi
        j_dot[..., 4] = 0.0
        return s_dot, j_dot
    s_dot = (1.0 - f_dot) * s_nexi + f_dot
    j_dot = np.empty(j_nexi.shape[:-1] + (5,), dtype=np.float64)
    j_dot[..., :4] = (1.0 - f_dot) * j_nexi
    j_dot[..., 4] = 1.0 - s_nexi
    return s_dot, j_dot


def nexi_dot_fast_batch(params, b, t, n_gl=32, use_numba=None):
    """Batched exact NEXI-Dot evaluation for `params` of shape (P, 5) = [tex, Di, De, f, f_dot]."""
    params = np.ascontiguousarray(params, dtype=np.float64)
    s_nexi = nexi_fast_batch(params[:, :4], b, t, n_gl=n_gl, use_numba=use_numba)
    f_dot = params[:, 4].reshape((params.shape[0],) + (1,) * (s_nexi.ndim - 1))
    return (1.0 - f_dot) * s_nexi + f_dot
