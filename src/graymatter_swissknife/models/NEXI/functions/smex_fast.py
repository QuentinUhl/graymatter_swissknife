"""
Apache-2.0 license

Copyright (c) 2023-2026 Quentin Uhl, Ileana O. Jelescu

Please cite the original SMEX model paper:
"Diffusion time dependence, power-law scaling, and exchange in gray matter"
Jonas L. Olesen, Leif Østergaard, Noam Shemesh, Sune N. Jespersen
NeuroImage, Volume 251, 118976 (2022).
https://doi.org/10.1016/j.neuroimage.2022.118976

as well as the graymatter_swissknife papers:
"Human gray matter microstructure mapped using neurite exchange imaging (NEXI) on a clinical scanner"
Quentin Uhl, Tommaso Pavan, Thorsten Feiweier, Gian Franco Piredda, Ileana O. Jelescu
Imaging Neuroscience (2025).
https://doi.org/10.1162/IMAG.a.32

"Reduced NEXI protocol for the quantification of human gray matter microstructure on the Connectome 2.0 scanner"
Quentin Uhl, Tommaso Pavan, Julianna Gerold, ..., Berkin Bilgic, Ileana O. Jelescu
Imaging Neuroscience (2026).
https://doi.org/10.1162/IMAG.a.1380

---

Fast and exact Olesen/Jespersen SMEX (Standard Model with Exchange) forward model and analytical Jacobian.

Key algorithmic improvements over legacy `scipy_smex_legacy.py`:
  1. Detailed-balance symmetrization (S_sym = D^{-1/2} S): the symmetric propagator satisfies
     S_tot = w^T exp(t_gap * A_0) w, eliminating the second gradient pulse analytically (~2x fewer steps).
  2. 4th-order Commutator-Free Magnus integrator (CF4:2) with automatic adaptive stepping (`n_steps=0`,
     error < 1e-7 across all physiological & preclinical regimes).
  3. Closed-form overflow- and singularity-free 2x2 symmetric matrix exponential and its EXACT
     analytical Frechet derivative Jacobian (fixing the diverging 6-term BCH series in legacy `expansion()`).
  4. Optional Numba JIT + parallel batching when `numba` is installed (`pip install "graymatter_swissknife[fast]"`),
     with a mathematically identical vectorized pure-NumPy fallback when `numba` is unavailable.
  5. Native support for scalar or per-shell variable `small_delta` and arbitrary N-D broadcastable shapes.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any
import numpy as np

nb: Any = None
try:
    import numba as _numba

    nb = _numba
    HAS_NUMBA = True
except ImportError:  # pragma: no cover - tested via use_numba=False
    HAS_NUMBA = False

# 2-point Gauss-Legendre nodes on [0, 1] and 4th-order Commutator-Free Magnus (CF4:2) weights
_C1 = 0.5 - math.sqrt(3.0) / 6.0
_C2 = 0.5 + math.sqrt(3.0) / 6.0
_A1 = 0.25 - math.sqrt(3.0) / 6.0
_A2 = 0.25 + math.sqrt(3.0) / 6.0


@lru_cache(maxsize=16)
def _gl_01(n_gl: int):
    """Cached Gauss-Legendre nodes and weights on [0, 1] for powder averaging over eps = cos(theta)."""
    x, w = np.polynomial.legendre.leggauss(int(n_gl))
    eps = np.ascontiguousarray(0.5 * (x + 1.0), dtype=np.float64)
    w_gl = np.ascontiguousarray(0.5 * w, dtype=np.float64)
    return eps, w_gl


@lru_cache(maxsize=16)
def _gl_01_sq(n_gl: int):
    """Cached squared Gauss-Legendre nodes `eps^2` and weights `w_gl` on [0, 1]."""
    eps, w_gl = _gl_01(n_gl)
    return np.ascontiguousarray(eps * eps, dtype=np.float64), w_gl


def _prep_smex_inputs(b, Delta, small_delta):
    """Fast-path broadcast of `(b, Delta, small_delta)` to contiguous 1D float64 arrays."""
    is_scalar = np.isscalar(b) and np.isscalar(Delta) and np.isscalar(small_delta)
    if (
        isinstance(b, np.ndarray)
        and isinstance(Delta, np.ndarray)
        and b.ndim == 1
        and b.shape == Delta.shape
        and b.dtype == np.float64
        and Delta.dtype == np.float64
        and b.flags["C_CONTIGUOUS"]
        and Delta.flags["C_CONTIGUOUS"]
    ):
        if np.isscalar(small_delta):
            return b, Delta, np.full(b.shape[0], float(small_delta), dtype=np.float64), b.shape, False
        if (
            isinstance(small_delta, np.ndarray)
            and small_delta.shape == b.shape
            and small_delta.dtype == np.float64
            and small_delta.flags["C_CONTIGUOUS"]
        ):
            return b, Delta, small_delta, b.shape, False
    bs, Dls, dls = np.broadcast_arrays(
        np.atleast_1d(np.asarray(b, dtype=np.float64)),
        np.atleast_1d(np.asarray(Delta, dtype=np.float64)),
        np.atleast_1d(np.asarray(small_delta, dtype=np.float64)),
    )
    return (
        np.ascontiguousarray(bs.ravel(), dtype=np.float64),
        np.ascontiguousarray(Dls.ravel(), dtype=np.float64),
        np.ascontiguousarray(dls.ravel(), dtype=np.float64),
        bs.shape,
        is_scalar,
    )


def _choose_n_steps_py(n_steps: int, dl: float, q2m: float, Di: float, De: float, inv_tex: float) -> int:
    if n_steps > 0:
        return int(n_steps)
    if dl <= 0.0:
        return 1
    d_max = Di if Di > De else De
    b_p = q2m * dl / 3.0
    eta = d_max * b_p
    rate = inv_tex * dl
    n_est = 3.0 + 1.45 * math.sqrt(max(eta, 0.0)) + 0.45 * math.sqrt(max(rate * eta, 0.0))
    return max(3, min(32, int(math.ceil(n_est))))


# --------------------------------------------------------------------------- Pure-NumPy vectorized backend
def _expm2_sym_np(a, c, d):
    """Vectorized overflow- and singularity-free 2x2 symmetric matrix exponential."""
    m = 0.5 * (a + d)
    dl = 0.5 * (a - d)
    s = np.hypot(dl, c)
    em = np.exp(m)
    ch = np.cosh(s)
    sh_s = np.where(s > 1e-7, np.sinh(s) / np.where(s > 1e-7, s, 1.0), 1.0 + s * s / 6.0)
    e00 = em * (ch + dl * sh_s)
    e01 = em * (c * sh_s)
    e11 = em * (ch - dl * sh_s)
    return e00, e01, e11


def _expm2_sym_and_deriv_np(a, c, d):
    """Vectorized 2x2 symmetric expm AND Frechet derivative coefficients (p, s_val, q)."""
    m = 0.5 * (a + d)
    dl = 0.5 * (a - d)
    s = np.hypot(dl, c)
    em = np.exp(m)
    ch = np.cosh(s)
    s2 = s * s
    big = s > 1e-4
    s_safe = np.where(big, s, 1.0)
    sh = np.sinh(s)
    sh_s = np.where(big, sh / s_safe, 1.0 + s2 / 6.0 + s2 * s2 / 120.0)
    phi = np.where(big, (ch - sh / s_safe) / (s_safe * s_safe), (1.0 / 3.0) + s2 / 30.0 + s2 * s2 / 840.0)
    p = em * ch
    s_val = em * sh_s
    q = em * phi
    return p + dl * s_val, c * s_val, p - dl * s_val, p, s_val, q


def _smex_pgse_signal_np(tex, Di, De, fi, bs, Dls, dls, TEs, R2i, R2e, eps2, w_gl, n_steps):
    """Pure-NumPy vectorized SMEX fast signal over all shells J and GL nodes W."""
    fe = 1.0 - fi
    inv_tex = 1.0 / tex if tex < 1e15 else 0.0
    rs = fe * inv_tex
    rb = fi * inv_tex
    c_ex = math.sqrt(fi * fe) * inv_tex if (fi > 0.0 and fe > 0.0) else 0.0
    sfi = math.sqrt(fi) if fi > 0.0 else 0.0
    sfe = math.sqrt(fe) if fe > 0.0 else 0.0
    has_r2 = (R2i != 0.0) or (R2e != 0.0)

    J = len(bs)
    Di_m = Di * eps2  # (W,)
    out = np.empty(J, dtype=np.float64)

    for j in range(J):
        b = float(bs[j])
        Dl = float(Dls[j])
        dl = float(dls[j])
        TE = float(TEs[j])
        if b <= 0.0 and not has_r2:
            out[j] = 1.0
            continue

        td = Dl - dl / 3.0
        q2m = b / td if b > 0.0 else 0.0
        ns = _choose_n_steps_py(n_steps, dl, q2m, Di, De, inv_tex)
        h = dl / ns
        t_gap = Dl - dl

        if has_r2:
            t0 = max(0.0, 0.5 * (TE - Dl - dl))
            if t0 > 0.0:
                e00, e01, e11 = _expm2_sym_np(t0 * (-rs - R2i), t0 * c_ex, t0 * (-rb - R2e))
                init0 = float(e00 * sfi + e01 * sfe)
                init1 = float(e01 * sfi + e11 * sfe)
            else:
                init0, init1 = sfi, sfe
            r00, r01, r11 = _expm2_sym_np(TE * (-rs - R2i), TE * c_ex, TE * (-rb - R2e))
            ref0 = float(sfi * (r00 * sfi + r01 * sfe) + sfe * (r01 * sfi + r11 * sfe))
        else:
            init0, init1, ref0 = sfi, sfe, 1.0

        w0 = np.full(len(eps2), init0, dtype=np.float64)
        w1 = np.full(len(eps2), init1, dtype=np.float64)

        if dl > 0.0 and q2m > 0.0:
            inv_n = 1.0 / ns
            h2 = 0.5 * h
            c1 = h2 * c_ex
            for s in range(ns):
                u1 = (s + _C1) * inv_n
                u2 = (s + _C2) * inv_n
                q2_1 = q2m * u1 * u1
                q2_2 = q2m * u2 * u2
                q2_s1 = _A2 * q2_1 + _A1 * q2_2
                q2_s2 = _A1 * q2_1 + _A2 * q2_2

                e00, e01, e11 = _expm2_sym_np(
                    h2 * (-rs - R2i) - h * q2_s1 * Di_m, c1, h2 * (-rb - R2e) - h * q2_s1 * De
                )
                t0_ = e00 * w0 + e01 * w1
                t1_ = e01 * w0 + e11 * w1

                e00, e01, e11 = _expm2_sym_np(
                    h2 * (-rs - R2i) - h * q2_s2 * Di_m, c1, h2 * (-rb - R2e) - h * q2_s2 * De
                )
                w0 = e00 * t0_ + e01 * t1_
                w1 = e01 * t0_ + e11 * t1_
        elif dl > 0.0:
            e00, e01, e11 = _expm2_sym_np(dl * (-rs - R2i), dl * c_ex, dl * (-rb - R2e))
            w0, w1 = e00 * w0 + e01 * w1, e01 * w0 + e11 * w1

        if t_gap > 0.0:
            g00, g01, g11 = _expm2_sym_np(
                t_gap * (-rs - R2i - q2m * Di_m),
                t_gap * c_ex,
                t_gap * (-rb - R2e - q2m * De),
            )
            val = w0 * (g00 * w0 + g01 * w1) + w1 * (g01 * w0 + g11 * w1)
        else:
            val = w0 * w0 + w1 * w1

        out[j] = float(np.dot(w_gl, val)) / ref0
    return out


def _smex_pgse_signal_and_jac_np(tex, Di, De, fi, bs, Dls, dls, eps2, w_gl, n_steps):
    """Pure-NumPy vectorized SMEX fast signal and EXACT analytical Frechet Jacobian w.r.t. [tex, Di, De, fi]."""
    fe = 1.0 - fi
    inv_tex = 1.0 / tex if tex < 1e15 else 0.0
    inv_tex2 = inv_tex * inv_tex
    sfi = math.sqrt(fi) if fi > 0.0 else 0.0
    sfe = math.sqrt(fe) if fe > 0.0 else 0.0
    sf = sfi * sfe

    rs = fe * inv_tex
    rb = fi * inv_tex
    c_ex = sf * inv_tex

    drs_tex = -fe * inv_tex2
    drb_tex = -fi * inv_tex2
    dc_tex = -sf * inv_tex2

    drs_fi = -inv_tex
    drb_fi = inv_tex
    dc_fi = (1.0 - 2.0 * fi) / (2.0 * sf) * inv_tex if sf > 1e-15 else 0.0
    dv0_0_fi = 0.5 / sfi if fi > 0.0 else 0.0
    dv0_1_fi = -0.5 / sfe if fe > 0.0 else 0.0

    J = len(bs)
    W = len(eps2)
    Di_m = Di * eps2
    S_out = np.empty(J, dtype=np.float64)
    J_out = np.empty((J, 4), dtype=np.float64)

    def _apply_step_and_deriv(w0, w1, dw0, dw1, a, c, d, da, dc, dd):
        e00, e01, e11, p_, s_, q_ = _expm2_sym_and_deriv_np(a, c, d)
        dl_ = 0.5 * (a - d)
        nw0 = e00 * w0 + e01 * w1
        nw1 = e01 * w0 + e11 * w1

        dm = 0.5 * (da + dd)
        ddl = 0.5 * (da - dd)
        beta = dl_ * ddl + c * dc
        de00 = dm * e00 + beta * (s_ + dl_ * q_) + s_ * ddl
        de01 = dm * e01 + beta * (c * q_) + s_ * dc
        de11 = dm * e11 + beta * (s_ - dl_ * q_) - s_ * ddl

        ndw0 = e00 * dw0 + e01 * dw1 + de00 * w0 + de01 * w1
        ndw1 = e01 * dw0 + e11 * dw1 + de01 * w0 + de11 * w1
        return nw0, nw1, ndw0, ndw1

    for j in range(J):
        b = float(bs[j])
        Dl = float(Dls[j])
        dl = float(dls[j])
        if b <= 0.0:
            S_out[j] = 1.0
            J_out[j, :] = 0.0
            continue

        td = Dl - dl / 3.0
        q2m = b / td
        ns = _choose_n_steps_py(n_steps, dl, q2m, Di, De, inv_tex)
        h = dl / ns
        h2 = 0.5 * h
        t_gap = Dl - dl
        inv_n = 1.0 / ns

        w0 = np.full(W, sfi, dtype=np.float64)
        w1 = np.full(W, sfe, dtype=np.float64)
        dw0 = np.zeros((4, W), dtype=np.float64)
        dw1 = np.zeros((4, W), dtype=np.float64)
        dw0[3, :] = dv0_0_fi
        dw1[3, :] = dv0_1_fi

        da_base = np.zeros((4, W), dtype=np.float64)
        dc_base = np.zeros((4, W), dtype=np.float64)
        dd_base = np.zeros((4, W), dtype=np.float64)

        if dl > 0.0:
            da_base[0, :] = -h2 * drs_tex
            dc_base[0, :] = h2 * dc_tex
            dd_base[0, :] = -h2 * drb_tex
            da_base[3, :] = -h2 * drs_fi
            dc_base[3, :] = h2 * dc_fi
            dd_base[3, :] = -h2 * drb_fi

            for s in range(ns):
                u1 = (s + _C1) * inv_n
                u2 = (s + _C2) * inv_n
                q2_1 = q2m * u1 * u1
                q2_2 = q2m * u2 * u2
                for q2_st in (_A2 * q2_1 + _A1 * q2_2, _A1 * q2_1 + _A2 * q2_2):
                    a = -h2 * rs - h * q2_st * Di_m
                    c = np.full(W, h2 * c_ex, dtype=np.float64)
                    d = np.full(W, -h2 * rb - h * q2_st * De, dtype=np.float64)
                    da_base[1, :] = -h * q2_st * eps2
                    dd_base[2, :] = -h * q2_st
                    w0, w1, dw0, dw1 = _apply_step_and_deriv(w0, w1, dw0, dw1, a, c, d, da_base, dc_base, dd_base)

        if t_gap > 0.0:
            a = t_gap * (-rs - q2m * Di_m)
            c = np.full(W, t_gap * c_ex, dtype=np.float64)
            d = np.full(W, t_gap * (-rb - q2m * De), dtype=np.float64)
            g00, g01, g11, p_, s_, q_ = _expm2_sym_and_deriv_np(a, c, d)
            dl_ = 0.5 * (a - d)
            gw0 = g00 * w0 + g01 * w1
            gw1 = g01 * w0 + g11 * w1
            S_out[j] = float(np.dot(w_gl, w0 * gw0 + w1 * gw1))

            da_g = np.zeros((4, W), dtype=np.float64)
            dc_g = np.zeros((4, W), dtype=np.float64)
            dd_g = np.zeros((4, W), dtype=np.float64)
            da_g[0, :] = -t_gap * drs_tex
            dc_g[0, :] = t_gap * dc_tex
            dd_g[0, :] = -t_gap * drb_tex
            da_g[1, :] = -t_gap * q2m * eps2
            dd_g[2, :] = -t_gap * q2m
            da_g[3, :] = -t_gap * drs_fi
            dc_g[3, :] = t_gap * dc_fi
            dd_g[3, :] = -t_gap * drb_fi

            dm = 0.5 * (da_g + dd_g)
            ddl = 0.5 * (da_g - dd_g)
            beta = dl_ * ddl + c * dc_g
            dg00 = dm * g00 + beta * (s_ + dl_ * q_) + s_ * ddl
            dg01 = dm * g01 + beta * (c * q_) + s_ * dc_g
            dg11 = dm * g11 + beta * (s_ - dl_ * q_) - s_ * ddl

            dS = 2.0 * (dw0 * gw0 + dw1 * gw1) + w0 * (dg00 * w0 + dg01 * w1) + w1 * (dg01 * w0 + dg11 * w1)
            J_out[j, :] = dS @ w_gl
        else:
            S_out[j] = float(np.dot(w_gl, w0 * w0 + w1 * w1))
            J_out[j, :] = (2.0 * (dw0 * w0 + dw1 * w1)) @ w_gl

    return S_out, J_out


# --------------------------------------------------------------------------- Optional Numba JIT backend
if HAS_NUMBA:

    @nb.njit(inline="always", fastmath=False)
    def _expm2_sym(a, c, d):
        m = 0.5 * (a + d)
        dl = 0.5 * (a - d)
        s = math.hypot(dl, c)
        em = math.exp(m)
        ch = math.cosh(s)
        sh_s = (math.sinh(s) / s) if s > 1e-7 else (1.0 + s * s / 6.0)
        return em * (ch + dl * sh_s), em * (c * sh_s), em * (ch - dl * sh_s)

    @nb.njit(inline="always", fastmath=False)
    def _expm2_sym_and_deriv(a, c, d):
        m = 0.5 * (a + d)
        dl = 0.5 * (a - d)
        s = math.hypot(dl, c)
        em = math.exp(m)
        ch = math.cosh(s)
        if s > 1e-4:
            sh = math.sinh(s)
            sh_s = sh / s
            phi = (ch - sh_s) / (s * s)
        else:
            s2 = s * s
            sh_s = 1.0 + s2 / 6.0 + s2 * s2 / 120.0
            phi = (1.0 / 3.0) + s2 / 30.0 + s2 * s2 / 840.0
        p = em * ch
        s_val = em * sh_s
        q = em * phi
        return p + dl * s_val, c * s_val, p - dl * s_val, p, s_val, q

    @nb.njit(inline="always", fastmath=False)
    def _choose_n_steps_nb(n_steps, dl, q2m, Di, De, inv_tex):
        if n_steps > 0:
            return n_steps
        if dl <= 0.0:
            return 1
        d_max = Di if Di > De else De
        b_p = q2m * dl / 3.0
        eta = d_max * b_p
        rate = inv_tex * dl
        n_est = (
            3.0
            + 1.45 * math.sqrt(eta if eta > 0.0 else 0.0)
            + 0.45 * math.sqrt(rate * eta if rate * eta > 0.0 else 0.0)
        )
        ns = int(math.ceil(n_est))
        if ns < 3:
            ns = 3
        elif ns > 32:
            ns = 32
        return ns

    @nb.njit(cache=True, fastmath=False)
    def _smex_pgse_signal_nb(tex, Di, De, fi, bs, Deltas, deltas, TEs, R2i, R2e, eps2, w_gl, n_steps):
        fe = 1.0 - fi
        inv_tex = 1.0 / tex if tex < 1e15 else 0.0
        rs = fe * inv_tex
        rb = fi * inv_tex
        c_ex = math.sqrt(fi * fe) * inv_tex if (fi > 0.0 and fe > 0.0) else 0.0
        v0_0 = math.sqrt(fi) if fi > 0.0 else 0.0
        v0_1 = math.sqrt(fe) if fe > 0.0 else 0.0
        has_r2 = (R2i != 0.0) or (R2e != 0.0)

        J = len(bs)
        W = len(eps2)
        out = np.empty(J, dtype=np.float64)

        for j in range(J):
            b = bs[j]
            Dl = Deltas[j]
            dl = deltas[j]
            TE = TEs[j]
            if b <= 0.0 and not has_r2:
                out[j] = 1.0
                continue

            td = Dl - dl / 3.0
            q2m = b / td if b > 0.0 else 0.0
            ns = _choose_n_steps_nb(n_steps, dl, q2m, Di, De, inv_tex)
            h = dl / ns
            t_gap = Dl - dl

            if has_r2:
                t0 = 0.5 * (TE - Dl - dl)
                if t0 < 0.0:
                    t0 = 0.0
                if t0 > 0.0:
                    e00, e01, e11 = _expm2_sym(t0 * (-rs - R2i), t0 * c_ex, t0 * (-rb - R2e))
                    init0 = e00 * v0_0 + e01 * v0_1
                    init1 = e01 * v0_0 + e11 * v0_1
                else:
                    init0 = v0_0
                    init1 = v0_1
                r00, r01, r11 = _expm2_sym(TE * (-rs - R2i), TE * c_ex, TE * (-rb - R2e))
                ref0 = v0_0 * (r00 * v0_0 + r01 * v0_1) + v0_1 * (r01 * v0_0 + r11 * v0_1)
            else:
                init0 = v0_0
                init1 = v0_1
                ref0 = 1.0

            acc = 0.0
            for m in range(W):
                Di_m = Di * eps2[m]
                w0 = init0
                w1 = init1
                if dl > 0.0 and q2m > 0.0:
                    inv_n = 1.0 / ns
                    h2 = 0.5 * h
                    c1 = h2 * c_ex
                    for s in range(ns):
                        u1 = (s + _C1) * inv_n
                        u2 = (s + _C2) * inv_n
                        q2_1 = q2m * u1 * u1
                        q2_2 = q2m * u2 * u2
                        q2_s1 = _A2 * q2_1 + _A1 * q2_2
                        q2_s2 = _A1 * q2_1 + _A2 * q2_2

                        e00, e01, e11 = _expm2_sym(
                            h2 * (-rs - R2i) - h * q2_s1 * Di_m, c1, h2 * (-rb - R2e) - h * q2_s1 * De
                        )
                        t0_ = e00 * w0 + e01 * w1
                        t1_ = e01 * w0 + e11 * w1

                        e00, e01, e11 = _expm2_sym(
                            h2 * (-rs - R2i) - h * q2_s2 * Di_m, c1, h2 * (-rb - R2e) - h * q2_s2 * De
                        )
                        w0 = e00 * t0_ + e01 * t1_
                        w1 = e01 * t0_ + e11 * t1_
                elif dl > 0.0:
                    e00, e01, e11 = _expm2_sym(dl * (-rs - R2i), dl * c_ex, dl * (-rb - R2e))
                    t0_ = e00 * w0 + e01 * w1
                    t1_ = e01 * w0 + e11 * w1
                    w0, w1 = t0_, t1_

                if t_gap > 0.0:
                    g00, g01, g11 = _expm2_sym(
                        t_gap * (-rs - R2i - q2m * Di_m),
                        t_gap * c_ex,
                        t_gap * (-rb - R2e - q2m * De),
                    )
                    val = w0 * (g00 * w0 + g01 * w1) + w1 * (g01 * w0 + g11 * w1)
                else:
                    val = w0 * w0 + w1 * w1
                acc += w_gl[m] * val

            out[j] = acc / ref0
        return out

    @nb.njit(cache=True, fastmath=False)
    def _smex_pgse_signal_and_jac_nb(tex, Di, De, fi, bs, Deltas, deltas, eps2, w_gl, n_steps):
        fe = 1.0 - fi
        inv_tex = 1.0 / tex if tex < 1e15 else 0.0
        inv_tex2 = inv_tex * inv_tex
        sfi = math.sqrt(fi) if fi > 0.0 else 0.0
        sfe = math.sqrt(fe) if fe > 0.0 else 0.0
        sf = sfi * sfe

        rs = fe * inv_tex
        rb = fi * inv_tex
        c_ex = sf * inv_tex

        drs_tex = -fe * inv_tex2
        drb_tex = -fi * inv_tex2
        dc_tex = -sf * inv_tex2

        drs_fi = -inv_tex
        drb_fi = inv_tex
        dc_fi = (1.0 - 2.0 * fi) / (2.0 * sf) * inv_tex if sf > 1e-15 else 0.0
        dv0_0_fi = 0.5 / sfi if fi > 0.0 else 0.0
        dv0_1_fi = -0.5 / sfe if fe > 0.0 else 0.0

        J = len(bs)
        W = len(eps2)
        S_out = np.empty(J, dtype=np.float64)
        J_out = np.empty((J, 4), dtype=np.float64)

        dw0 = np.empty(4, dtype=np.float64)
        dw1 = np.empty(4, dtype=np.float64)
        dt0 = np.empty(4, dtype=np.float64)
        dt1 = np.empty(4, dtype=np.float64)

        for j in range(J):
            b = bs[j]
            Dl = Deltas[j]
            dl = deltas[j]
            if b <= 0.0:
                S_out[j] = 1.0
                for p in range(4):
                    J_out[j, p] = 0.0
                continue

            td = Dl - dl / 3.0
            q2m = b / td
            ns = _choose_n_steps_nb(n_steps, dl, q2m, Di, De, inv_tex)
            h = dl / ns
            h2 = 0.5 * h
            t_gap = Dl - dl
            inv_n = 1.0 / ns

            acc_s = 0.0
            acc_j0 = 0.0
            acc_j1 = 0.0
            acc_j2 = 0.0
            acc_j3 = 0.0

            for m in range(W):
                e2 = eps2[m]
                Di_m = Di * e2
                w0 = sfi
                w1 = sfe
                dw0[0] = 0.0
                dw0[1] = 0.0
                dw0[2] = 0.0
                dw0[3] = dv0_0_fi
                dw1[0] = 0.0
                dw1[1] = 0.0
                dw1[2] = 0.0
                dw1[3] = dv0_1_fi

                if dl > 0.0:
                    for s in range(ns):
                        u1 = (s + _C1) * inv_n
                        u2 = (s + _C2) * inv_n
                        q2_1 = q2m * u1 * u1
                        q2_2 = q2m * u2 * u2

                        # Stage 1
                        q2_st = _A2 * q2_1 + _A1 * q2_2
                        a = -h2 * rs - h * q2_st * Di_m
                        c = h2 * c_ex
                        d = -h2 * rb - h * q2_st * De
                        e00, e01, e11, p_, s_, q_ = _expm2_sym_and_deriv(a, c, d)
                        dl_ = 0.5 * (a - d)
                        t0 = e00 * w0 + e01 * w1
                        t1 = e01 * w0 + e11 * w1

                        for idx_p in range(4):
                            if idx_p == 0:
                                da = -h2 * drs_tex
                                dc = h2 * dc_tex
                                dd = -h2 * drb_tex
                            elif idx_p == 1:
                                da = -h * q2_st * e2
                                dc = 0.0
                                dd = 0.0
                            elif idx_p == 2:
                                da = 0.0
                                dc = 0.0
                                dd = -h * q2_st
                            else:
                                da = -h2 * drs_fi
                                dc = h2 * dc_fi
                                dd = -h2 * drb_fi
                            dm = 0.5 * (da + dd)
                            ddl = 0.5 * (da - dd)
                            beta = dl_ * ddl + c * dc
                            de00 = dm * e00 + beta * (s_ + dl_ * q_) + s_ * ddl
                            de01 = dm * e01 + beta * (c * q_) + s_ * dc
                            de11 = dm * e11 + beta * (s_ - dl_ * q_) - s_ * ddl
                            dt0[idx_p] = e00 * dw0[idx_p] + e01 * dw1[idx_p] + de00 * w0 + de01 * w1
                            dt1[idx_p] = e01 * dw0[idx_p] + e11 * dw1[idx_p] + de01 * w0 + de11 * w1

                        # Stage 2
                        q2_st = _A1 * q2_1 + _A2 * q2_2
                        a = -h2 * rs - h * q2_st * Di_m
                        c = h2 * c_ex
                        d = -h2 * rb - h * q2_st * De
                        e00, e01, e11, p_, s_, q_ = _expm2_sym_and_deriv(a, c, d)
                        dl_ = 0.5 * (a - d)
                        w0 = e00 * t0 + e01 * t1
                        w1 = e01 * t0 + e11 * t1

                        for idx_p in range(4):
                            if idx_p == 0:
                                da = -h2 * drs_tex
                                dc = h2 * dc_tex
                                dd = -h2 * drb_tex
                            elif idx_p == 1:
                                da = -h * q2_st * e2
                                dc = 0.0
                                dd = 0.0
                            elif idx_p == 2:
                                da = 0.0
                                dc = 0.0
                                dd = -h * q2_st
                            else:
                                da = -h2 * drs_fi
                                dc = h2 * dc_fi
                                dd = -h2 * drb_fi
                            dm = 0.5 * (da + dd)
                            ddl = 0.5 * (da - dd)
                            beta = dl_ * ddl + c * dc
                            de00 = dm * e00 + beta * (s_ + dl_ * q_) + s_ * ddl
                            de01 = dm * e01 + beta * (c * q_) + s_ * dc
                            de11 = dm * e11 + beta * (s_ - dl_ * q_) - s_ * ddl
                            dw0[idx_p] = e00 * dt0[idx_p] + e01 * dt1[idx_p] + de00 * t0 + de01 * t1
                            dw1[idx_p] = e01 * dt0[idx_p] + e11 * dt1[idx_p] + de01 * t0 + de11 * t1

                wm = w_gl[m]
                if t_gap > 0.0:
                    a = t_gap * (-rs - q2m * Di_m)
                    c = t_gap * c_ex
                    d = t_gap * (-rb - q2m * De)
                    g00, g01, g11, p_, s_, q_ = _expm2_sym_and_deriv(a, c, d)
                    dl_ = 0.5 * (a - d)
                    gw0 = g00 * w0 + g01 * w1
                    gw1 = g01 * w0 + g11 * w1
                    acc_s += wm * (w0 * gw0 + w1 * gw1)

                    for idx_p in range(4):
                        if idx_p == 0:
                            da = -t_gap * drs_tex
                            dc = t_gap * dc_tex
                            dd = -t_gap * drb_tex
                        elif idx_p == 1:
                            da = -t_gap * q2m * e2
                            dc = 0.0
                            dd = 0.0
                        elif idx_p == 2:
                            da = 0.0
                            dc = 0.0
                            dd = -t_gap * q2m
                        else:
                            da = -t_gap * drs_fi
                            dc = t_gap * dc_fi
                            dd = -t_gap * drb_fi
                        dm = 0.5 * (da + dd)
                        ddl = 0.5 * (da - dd)
                        beta = dl_ * ddl + c * dc
                        dg00 = dm * g00 + beta * (s_ + dl_ * q_) + s_ * ddl
                        dg01 = dm * g01 + beta * (c * q_) + s_ * dc
                        dg11 = dm * g11 + beta * (s_ - dl_ * q_) - s_ * ddl
                        dval = (
                            2.0 * (dw0[idx_p] * gw0 + dw1[idx_p] * gw1)
                            + w0 * (dg00 * w0 + dg01 * w1)
                            + w1 * (dg01 * w0 + dg11 * w1)
                        )
                        if idx_p == 0:
                            acc_j0 += wm * dval
                        elif idx_p == 1:
                            acc_j1 += wm * dval
                        elif idx_p == 2:
                            acc_j2 += wm * dval
                        else:
                            acc_j3 += wm * dval
                else:
                    acc_s += wm * (w0 * w0 + w1 * w1)
                    acc_j0 += wm * 2.0 * (dw0[0] * w0 + dw1[0] * w1)
                    acc_j1 += wm * 2.0 * (dw0[1] * w0 + dw1[1] * w1)
                    acc_j2 += wm * 2.0 * (dw0[2] * w0 + dw1[2] * w1)
                    acc_j3 += wm * 2.0 * (dw0[3] * w0 + dw1[3] * w1)

            S_out[j] = acc_s
            J_out[j, 0] = acc_j0
            J_out[j, 1] = acc_j1
            J_out[j, 2] = acc_j2
            J_out[j, 3] = acc_j3

        return S_out, J_out

    @nb.njit(cache=True, parallel=True, fastmath=False)
    def _smex_pgse_batch_nb(params, bs, Deltas, deltas, TEs, eps2, w_gl, n_steps):
        P = params.shape[0]
        J = len(bs)
        out = np.empty((P, J), dtype=np.float64)
        for p in nb.prange(P):
            res = _smex_pgse_signal_nb(
                params[p, 0],
                params[p, 1],
                params[p, 2],
                params[p, 3],
                bs,
                Deltas,
                deltas,
                TEs,
                0.0,
                0.0,
                eps2,
                w_gl,
                n_steps,
            )
            for j in range(J):
                out[p, j] = res[j]
        return out


# --------------------------------------------------------------------------- Public Python API
def smex_fast_signal(
    tex, Di, De, fi, b, Delta, small_delta, TE=None, R2i=0.0, R2e=0.0, n_gl=20, n_steps=0, use_numba=None
):
    """Compute the exact accelerated SMEX fast powder-averaged PGSE signal.

    Uses detailed-balance Pulse-1 symmetrization and 4th-order Commutator-Free Magnus
    (`CF4:2`) integration (Numba JIT when available, pure-NumPy fallback otherwise).

    Parameters
    ----------
    tex : float
        Inter-compartment exchange time in ms.
    Di : float
        Intra-neurite diffusivity in µm²/ms.
    De : float
        Extra-cellular diffusivity in µm²/ms.
    fi : float
        Intra-neurite signal fraction in [0, 1].
    b : float or ndarray
        Diffusion b-values in ms/µm².
    Delta : float or ndarray
        Diffusion pulse separation Δ in ms.
    small_delta : float or ndarray
        Gradient pulse duration δ in ms.
    TE : float or ndarray, optional
        Echo time in ms (only used when `R2i != 0` or `R2e != 0`).
    R2i, R2e : float, optional
        Intra- and extra-neurite transverse relaxation rates in 1/ms. Default is 0.0.
    n_gl : int, optional
        Number of Gauss-Legendre angular quadrature nodes on [0, 1]. Default is 20.
    n_steps : int, optional
        Number of `CF4:2` time steps per pulse (`0` selects adaptive step count automatically).
    use_numba : bool or None, optional
        Force Numba (`True`), force pure NumPy (`False`), or auto-detect (`None`).

    Returns
    -------
    signal : float or ndarray
        Powder-averaged PGSE signal matching the broadcasted shape of `(b, Delta, small_delta)`.
    """
    is_scalar = np.isscalar(b) and np.isscalar(Delta) and np.isscalar(small_delta)
    bs, Dls, dls = np.broadcast_arrays(
        np.atleast_1d(np.asarray(b, dtype=np.float64)),
        np.atleast_1d(np.asarray(Delta, dtype=np.float64)),
        np.atleast_1d(np.asarray(small_delta, dtype=np.float64)),
    )
    out_shape = bs.shape
    bs_f = np.ascontiguousarray(bs.ravel(), dtype=np.float64)
    Dls_f = np.ascontiguousarray(Dls.ravel(), dtype=np.float64)
    dls_f = np.ascontiguousarray(dls.ravel(), dtype=np.float64)
    if TE is None:
        TEs_f = np.ascontiguousarray(Dls_f + dls_f, dtype=np.float64)
    else:
        TEs_f = np.ascontiguousarray(
            np.broadcast_to(np.asarray(TE, dtype=np.float64), out_shape).ravel(), dtype=np.float64
        )

    eps, w_gl = _gl_01(n_gl)
    eps2 = np.ascontiguousarray(eps * eps, dtype=np.float64)
    nb_flag = HAS_NUMBA if use_numba is None else (bool(use_numba) and HAS_NUMBA)

    if nb_flag:
        S = _smex_pgse_signal_nb(
            float(tex),
            float(Di),
            float(De),
            float(fi),
            bs_f,
            Dls_f,
            dls_f,
            TEs_f,
            float(R2i),
            float(R2e),
            eps2,
            w_gl,
            int(n_steps),
        )
    else:
        S = _smex_pgse_signal_np(
            float(tex),
            float(Di),
            float(De),
            float(fi),
            bs_f,
            Dls_f,
            dls_f,
            TEs_f,
            float(R2i),
            float(R2e),
            eps2,
            w_gl,
            int(n_steps),
        )
    return float(S[0]) if is_scalar else S.reshape(out_shape)


def smex_fast_signal_and_jacobian(tex, Di, De, fi, b, Delta, small_delta, n_gl=20, n_steps=0, use_numba=None):
    """Compute the exact accelerated SMEX fast signal and analytical Fréchet Jacobian.

    Parameters
    ----------
    tex : float
        Inter-compartment exchange time in ms.
    Di : float
        Intra-neurite diffusivity in µm²/ms.
    De : float
        Extra-cellular diffusivity in µm²/ms.
    fi : float
        Intra-neurite signal fraction in [0, 1].
    b : float or ndarray
        Diffusion b-values in ms/µm².
    Delta : float or ndarray
        Diffusion pulse separation Δ in ms.
    small_delta : float or ndarray
        Gradient pulse duration δ in ms.
    n_gl : int, optional
        Number of Gauss-Legendre angular quadrature nodes on [0, 1]. Default is 20.
    n_steps : int, optional
        Number of `CF4:2` time steps per pulse (`0` selects adaptive step count automatically).
    use_numba : bool or None, optional
        Force Numba (`True`), force pure NumPy (`False`), or auto-detect (`None`).

    Returns
    -------
    signal : float or ndarray
        Powder-averaged PGSE signal.
    jacobian : ndarray
        Partial derivatives w.r.t. `[tex, Di, De, fi]` with trailing axis of length 4.
    """
    bs_f, Dls_f, dls_f, out_shape, is_scalar = _prep_smex_inputs(b, Delta, small_delta)

    eps2, w_gl = _gl_01_sq(n_gl)
    nb_flag = HAS_NUMBA if use_numba is None else (bool(use_numba) and HAS_NUMBA)

    if nb_flag:
        S, J = _smex_pgse_signal_and_jac_nb(
            float(tex),
            float(Di),
            float(De),
            float(fi),
            bs_f,
            Dls_f,
            dls_f,
            eps2,
            w_gl,
            int(n_steps),
        )
    else:
        S, J = _smex_pgse_signal_and_jac_np(
            float(tex),
            float(Di),
            float(De),
            float(fi),
            bs_f,
            Dls_f,
            dls_f,
            eps2,
            w_gl,
            int(n_steps),
        )
    if is_scalar:
        return float(S[0]), J[0]
    return S.reshape(out_shape), J.reshape(out_shape + (4,))


def smex_fast_batch(params, b, Delta, small_delta, TE=None, n_gl=20, n_steps=0, use_numba=None):
    """Batched SMEX fast forward evaluation for dictionary / grid-search initialization.

    Parameters
    ----------
    params : ndarray, shape (P, 4)
        Parameter combinations ordered as `[tex, Di, De, fi]`.
    b : float or ndarray
        Diffusion b-values in ms/µm².
    Delta : float or ndarray
        Diffusion pulse separation Δ in ms.
    small_delta : float or ndarray
        Gradient pulse duration δ in ms.
    TE : float or ndarray, optional
        Echo time in ms.
    n_gl : int, optional
        Number of Gauss-Legendre angular quadrature nodes on [0, 1]. Default is 20.
    n_steps : int, optional
        Number of `CF4:2` time steps per pulse (`0` selects adaptive step count automatically).
    use_numba : bool or None, optional
        Force Numba (`True`), force pure NumPy (`False`), or auto-detect (`None`).

    Returns
    -------
    signals : ndarray, shape (P, *b.shape)
        Predicted powder-averaged signals for all `P` parameter combinations.
    """
    params = np.ascontiguousarray(params, dtype=np.float64)
    bs, Dls, dls = np.broadcast_arrays(
        np.atleast_1d(np.asarray(b, dtype=np.float64)),
        np.atleast_1d(np.asarray(Delta, dtype=np.float64)),
        np.atleast_1d(np.asarray(small_delta, dtype=np.float64)),
    )
    out_shape = bs.shape
    bs_f = np.ascontiguousarray(bs.ravel(), dtype=np.float64)
    Dls_f = np.ascontiguousarray(Dls.ravel(), dtype=np.float64)
    dls_f = np.ascontiguousarray(dls.ravel(), dtype=np.float64)
    TEs_f = np.ascontiguousarray(
        (Dls_f + dls_f) if TE is None else np.broadcast_to(np.asarray(TE, float), out_shape).ravel()
    )
    eps, w_gl = _gl_01(n_gl)
    eps2 = np.ascontiguousarray(eps * eps, dtype=np.float64)
    nb_flag = HAS_NUMBA if use_numba is None else (bool(use_numba) and HAS_NUMBA)

    if nb_flag:
        res = _smex_pgse_batch_nb(params, bs_f, Dls_f, dls_f, TEs_f, eps2, w_gl, int(n_steps))
    else:
        res = np.empty((params.shape[0], len(bs_f)), dtype=np.float64)
        for p in range(params.shape[0]):
            res[p] = _smex_pgse_signal_np(
                params[p, 0],
                params[p, 1],
                params[p, 2],
                params[p, 3],
                bs_f,
                Dls_f,
                dls_f,
                TEs_f,
                0.0,
                0.0,
                eps2,
                w_gl,
                int(n_steps),
            )
    return res.reshape((params.shape[0],) + out_shape)
