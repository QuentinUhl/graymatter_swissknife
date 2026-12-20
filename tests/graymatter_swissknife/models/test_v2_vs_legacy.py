# SPDX-FileCopyrightText: 2023-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Equivalence and numerical superiority tests comparing v2.x solvers against frozen v1.4.3 legacy references."""

import time
import numpy as np
import pytest

from graymatter_swissknife.models.legacy import (
    rice_mean_legacy,
    scipy_nexi_dot_legacy,
    scipy_nexi_legacy,
    scipy_sandi_legacy,
    scipy_sandix_legacy,
    scipy_smex_legacy,
    scipy_sphere_legacy,
)
from graymatter_swissknife.models.NEXI.functions.nexi_fast import (
    nexi_dot_fast_signal,
    nexi_dot_fast_signal_and_jacobian,
    nexi_fast_signal,
    nexi_fast_signal_and_jacobian,
)
from graymatter_swissknife.models.NEXI.functions.scipy_nexi_dot import nexi_dot_jacobian
from graymatter_swissknife.models.NEXI.functions.smex_fast import (
    smex_fast_signal,
    smex_fast_signal_and_jacobian,
)
from graymatter_swissknife.models.NEXI.smex import Smex
from graymatter_swissknife.models.noise.rice_mean import rice_mean, rice_mean_and_jacobian
from graymatter_swissknife.models.parameters.acq_parameters import AcquisitionParameters
from graymatter_swissknife.models.SANDI.functions.scipy_sandi import sandi_jacobian, sandi_signal
from graymatter_swissknife.models.SANDI.sandi import Sandi
from graymatter_swissknife.models.SANDIX.functions.scipy_sandix import sandix_concat, sandix_signal
from graymatter_swissknife.models.struct_functions.scipy_sphere import (
    moving_d0_sphere_jacobian,
    sphere_jacobian,
    sphere_murdaycotts,
)
from graymatter_swissknife.nls.gridsearch import find_nls_initialization


def test_nexi_v2_matches_legacy_quad_vec_and_is_faster():
    """NEXI fast (32-pt GL) matches legacy quad_vec to < 1e-14 (signal) & < 1e-13 (Jac) and is much faster."""
    b = np.array([1.0, 2.5, 5.0, 10.0, 1.0, 5.0, 10.0, 15.0], dtype=float)
    td = np.array([12.0, 12.0, 20.0, 20.0, 45.0, 45.0, 45.0, 45.0], dtype=float)

    cases = [
        (3.0, 2.8, 0.8, 0.45),
        (25.0, 2.3, 0.9, 0.55),
        (120.0, 3.0, 0.6, 0.35),
    ]
    for tex, Di, De, f in cases:
        s_leg = scipy_nexi_legacy.nexi_signal(tex, Di, De, De, f, b, td)
        j_leg = scipy_nexi_legacy.nexi_jacobian(tex, Di, De, De, f, b, td)

        for use_nb in (False, True):
            s_v2 = nexi_fast_signal(tex, Di, De, De, f, b, td, use_numba=use_nb)
            s_v2_j, j_v2 = nexi_fast_signal_and_jacobian(tex, Di, De, De, f, b, td, use_numba=use_nb)
            np.testing.assert_allclose(s_v2, s_leg, rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(s_v2_j, s_leg, rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(j_v2, j_leg, rtol=1e-13, atol=1e-13)

    # Warmup & speed superiority check (v2 must be significantly faster than legacy quad_vec)
    _ = nexi_fast_signal(25.0, 2.5, 0.8, 0.8, 0.5, b, td)
    t0 = time.perf_counter()
    for _ in range(10):
        scipy_nexi_legacy.nexi_signal(25.0, 2.5, 0.8, 0.8, 0.5, b, td)
    t_leg = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(10):
        nexi_fast_signal(25.0, 2.5, 0.8, 0.8, 0.5, b, td)
    t_v2 = time.perf_counter() - t0
    assert t_v2 < t_leg


def test_nexi_dot_v2_matches_legacy_and_fixes_tex_zero():
    """NEXI-Dot fast matches legacy quad_vec to < 1e-13 and fixes legacy IndexError at tex == 0."""
    b = np.array([1.0, 3.0, 6.0, 10.0], dtype=float)
    td = np.array([20.0, 20.0, 45.0, 45.0], dtype=float)

    s_leg = scipy_nexi_dot_legacy.nexi_dot_signal(20.0, 2.5, 0.8, 0.8, 0.45, 0.05, b, td)
    j_leg = scipy_nexi_dot_legacy.nexi_dot_jacobian(20.0, 2.5, 0.8, 0.8, 0.45, 0.05, b, td)
    s_v2 = nexi_dot_fast_signal(20.0, 2.5, 0.8, 0.8, 0.45, 0.05, b, td)
    s_v2_j, j_v2 = nexi_dot_fast_signal_and_jacobian(20.0, 2.5, 0.8, 0.8, 0.45, 0.05, b, td)
    np.testing.assert_allclose(s_v2, s_leg, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(s_v2_j, s_leg, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(j_v2, j_leg, rtol=1e-13, atol=1e-13)

    # Superiority: legacy crashed with IndexError at tex == 0; v2 handles it cleanly
    with pytest.raises(IndexError):
        scipy_nexi_dot_legacy.nexi_dot_jacobian(0.0, 2.5, 0.8, 0.8, 0.45, 0.05, b, td)
    j0_v2 = nexi_dot_jacobian(0.0, 2.5, 0.8, 0.8, 0.45, 0.05, b, td)
    assert j0_v2.shape == (4, 5) and np.all(np.isfinite(j0_v2))


def test_smex_v2_matches_legacy_signal_and_beats_legacy_jacobian():
    """SMEX fast matches legacy RK45 signal while fixing legacy's diverging 6-term BCH Jacobian at high b*Di."""
    # 1. Signal equivalence across physiological regimes
    b = np.array([1.0, 3.0, 6.0, 10.0], dtype=float)
    delta = np.array([25.0, 25.0, 45.0, 45.0], dtype=float)
    small_delta = 10.0

    for tex, Di, De, f in [(15.0, 2.4, 0.8, 0.5), (50.0, 2.8, 0.7, 0.4)]:
        s_leg = scipy_smex_legacy.smex_signal(tex, Di, De, f, b, delta, small_delta)
        s_v2 = smex_fast_signal(tex, Di, De, f, b, delta, small_delta)
        np.testing.assert_allclose(s_v2, s_leg, rtol=1e-5, atol=1e-6)

    # 2. Numerical superiority on Jacobian at high b*Di (where legacy 6-term BCH series diverges)
    b_hi = np.array([10.0, 15.0], dtype=float)
    d_hi = np.array([35.0, 45.0], dtype=float)
    sd_hi = 15.0
    p = np.array([10.0, 3.0, 0.8, 0.5], dtype=float)

    _, j_v2 = smex_fast_signal_and_jacobian(p[0], p[1], p[2], p[3], b_hi, d_hi, sd_hi)
    j_leg = scipy_smex_legacy.smex_jacobian(p[0], p[1], p[2], p[3], b_hi, d_hi, sd_hi)

    # High-precision central finite-difference reference of the exact signal (n_steps=32)
    j_fd = np.empty_like(j_v2)
    eps = 1e-6
    for k in range(4):
        dp = np.zeros(4)
        dp[k] = eps * max(1.0, abs(p[k]))
        sp = smex_fast_signal(*(p + dp), b_hi, d_hi, sd_hi, n_steps=32)
        sm = smex_fast_signal(*(p - dp), b_hi, d_hi, sd_hi, n_steps=32)
        j_fd[:, k] = (sp - sm) / (2.0 * dp[k])

    err_v2 = float(np.max(np.abs(j_v2 - j_fd)))
    err_leg = float(np.max(np.abs(j_leg - j_fd)))
    assert err_v2 < 1e-6, f"SMEX fast Jacobian error too large: {err_v2}"
    assert err_leg > 100.0 * err_v2, f"Expected legacy BCH Jacobian ({err_leg}) to be far worse than v2 ({err_v2})"


def test_sphere_v2_matches_legacy_and_supports_array_small_delta():
    """Fused Numba/NumPy Murday-Cotts sphere matches legacy to < 1e-14 and fixes array small_delta AxisError."""
    b = np.array([1.0, 3.0, 6.0, 10.0], dtype=float)
    delta = np.array([20.0, 20.0, 45.0, 45.0], dtype=float)
    sd = 10.0

    for r in (3.0, 9.0, 20.0):
        s_leg = scipy_sphere_legacy.sphere_murdaycotts(r, 3.0, b, delta, sd)
        sj_leg, j_leg = scipy_sphere_legacy.sphere_jacobian(r, 3.0, b, delta, sd)
        sm_leg, jr_leg, jd_leg = scipy_sphere_legacy.moving_d0_sphere_jacobian(r, 3.0, b, delta, sd)

        s_v2 = sphere_murdaycotts(r, 3.0, b, delta, sd)
        sj_v2, j_v2 = sphere_jacobian(r, 3.0, b, delta, sd)
        sm_v2, jr_v2, jd_v2 = moving_d0_sphere_jacobian(r, 3.0, b, delta, sd)

        np.testing.assert_allclose(s_v2, s_leg, rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(sj_v2, sj_leg, rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(j_v2, j_leg, rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(sm_v2, sm_leg, rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(jr_v2, jr_leg, rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(jd_v2, jd_leg, rtol=1e-14, atol=1e-15)

    # Superiority: array small_delta crashed legacy np.max(ndim1, ndim2) with AxisError
    sd_arr = np.array([5.0, 8.0, 10.0, 12.0], dtype=float)
    with pytest.raises(np.exceptions.AxisError):
        scipy_sphere_legacy.sphere_murdaycotts(8.0, 3.0, b, delta, sd_arr)
    s_arr, j_arr = sphere_jacobian(8.0, 3.0, b, delta, sd_arr)
    assert s_arr.shape == (4,) and j_arr.shape == (4,) and np.all(np.isfinite(j_arr))


def test_rice_mean_v2_matches_legacy_hyp1f1_and_supports_2d_protocols():
    """Cubic-Hermite LUT rice_mean matches legacy hyp1f1 to < 5e-12 and fixes 2D protocol hstack crash."""
    nu = np.concatenate([np.linspace(0.0, 1.0, 500), np.geomspace(1.0, 15.0, 100)])
    sigma = 0.05
    dnu = np.column_stack([np.ones_like(nu), 0.5 * np.ones_like(nu)])

    mu_leg, jac_leg = rice_mean_legacy.rice_mean_and_jacobian(nu, sigma, dnu)
    mu_v2, jac_v2 = rice_mean_and_jacobian(nu, sigma, dnu)
    np.testing.assert_allclose(rice_mean(nu, sigma), mu_leg, rtol=5e-12, atol=1e-14)
    np.testing.assert_allclose(mu_v2, mu_leg, rtol=5e-12, atol=1e-14)
    np.testing.assert_allclose(jac_v2, jac_leg, rtol=5e-12, atol=5e-12)

    # Superiority: 2D (n_b, n_td) protocol crashed legacy np.hstack; v2 handles arbitrary N-D shapes
    nu_2d = np.array([[0.8, 0.5], [0.3, 0.1]])
    dnu_2d = np.ones((2, 2, 4))
    with pytest.raises(ValueError):
        rice_mean_legacy.rice_mean_and_jacobian(nu_2d, 0.05, dnu_2d)
    mu_2d, jac_2d = rice_mean_and_jacobian(nu_2d, 0.05, dnu_2d)
    assert mu_2d.shape == (2, 2) and jac_2d.shape == (2, 2, 5)


def test_sandi_and_sandix_v2_match_legacy_and_fix_legacy_bugs():
    """SANDI & SANDIX v2 match legacy signals while fixing legacy 2D SANDI transpose & SANDIX BCH Jacobian."""
    b_1d = np.array([1.0, 3.0, 6.0, 10.0], dtype=float)
    d_1d = np.array([25.0, 25.0, 45.0, 45.0], dtype=float)
    sd = 10.0

    # SANDI 1D exact equivalence
    s_leg = scipy_sandi_legacy.sandi_signal(2.5, 0.8, 0.5, 8.0, 0.25, b_1d, d_1d, sd)
    sj_leg, j_leg = scipy_sandi_legacy.sandi_jacobian(2.5, 0.8, 0.5, 8.0, 0.25, b_1d, d_1d, sd)
    s_v2 = sandi_signal(2.5, 0.8, 0.5, 8.0, 0.25, b_1d, d_1d, sd)
    sj_v2, j_v2 = sandi_jacobian(2.5, 0.8, 0.5, 8.0, 0.25, b_1d, d_1d, sd)
    np.testing.assert_allclose(s_v2, s_leg, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(sj_v2, sj_leg, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(j_v2, j_leg, rtol=1e-14, atol=1e-15)

    # Superiority: legacy SANDI 2D Jacobian returned transposed shape (n_td, n_b, 5) instead of (n_b, n_td, 5)
    b_2d = np.array([[1.0, 1.0], [5.0, 5.0], [10.0, 10.0]])
    d_2d = np.array([[20.0, 45.0], [20.0, 45.0], [20.0, 45.0]])
    _, j2_leg = scipy_sandi_legacy.sandi_jacobian(2.5, 0.8, 0.5, 8.0, 0.25, b_2d, d_2d, sd)
    _, j2_v2 = sandi_jacobian(2.5, 0.8, 0.5, 8.0, 0.25, b_2d, d_2d, sd)
    assert j2_leg.shape == (2, 3, 5)  # Legacy bug: swapped axes!
    assert j2_v2.shape == (3, 2, 5)  # v2 fix: matches (n_b, n_td, 5)!

    # SANDIX 1D signal equivalence & Jacobian superiority at high b*Di
    sx_leg = scipy_sandix_legacy.sandix_signal(20.0, 2.5, 0.8, 0.55, 8.0, 0.25, b_1d, d_1d, sd)
    sx_v2 = sandix_signal(20.0, 2.5, 0.8, 0.55, 8.0, 0.25, b_1d, d_1d, sd)
    np.testing.assert_allclose(sx_v2, sx_leg, rtol=1e-5, atol=1e-6)

    p_hi = np.array([10.0, 3.0, 0.8, 0.55, 8.0, 0.25], dtype=float)
    b_hi = np.array([10.0, 15.0], dtype=float)
    d_hi = np.array([35.0, 45.0], dtype=float)
    c_v2 = sandix_concat(*p_hi, b_hi, d_hi, 15.0)
    c_leg = scipy_sandix_legacy.sandix_concat(*p_hi, b_hi, d_hi, 15.0)
    j_fd = np.empty((2, 6), dtype=float)
    for k in range(6):
        dp = np.zeros(6)
        dp[k] = 1e-6 * max(1.0, abs(p_hi[k]))
        sp = sandix_signal(*(p_hi + dp), b_hi, d_hi, 15.0)
        sm = sandix_signal(*(p_hi - dp), b_hi, d_hi, 15.0)
        j_fd[:, k] = (sp - sm) / (2.0 * dp[k])
    err_sx_v2 = float(np.max(np.abs(c_v2[:, 1:7] - j_fd)))
    err_sx_leg = float(np.max(np.abs(c_leg[:, 1:7] - j_fd)))
    assert err_sx_v2 < 1e-5
    assert err_sx_leg > 100.0 * err_sx_v2


def test_optimized_log_grid_beats_legacy_linear_grid_on_fast_exchange_and_small_soma():
    """v2 log-spaced t_ex/rs + Di>=De grid gives strictly lower initial MSE than legacy uniform linear grids."""
    b = np.array([1.0, 2.5, 5.0, 10.0, 1.0, 2.5, 5.0, 10.0], dtype=float)
    delta = np.array([15.0, 15.0, 15.0, 15.0, 45.0, 45.0, 45.0, 45.0], dtype=float)
    acq = AcquisitionParameters(b, delta, small_delta=5.0)

    # Fast-exchange SMEX voxels (t_ex in [2, 6] ms) where legacy linear [1..150] grid had 0 points below 11.6 ms!
    smex = Smex()
    gt_smex = np.array(
        [
            [2.0, 2.5, 0.8, 0.45],
            [3.5, 2.7, 0.7, 0.55],
            [5.0, 2.3, 0.9, 0.40],
        ],
        dtype=float,
    )
    sig_smex = smex.get_signal_batch(gt_smex, acq)

    # Legacy uniform linear grid [12, 12, 10, 8] without Di>=De filtering (11,520 pts, first t_ex node = 12.46 ms!)
    lin_axes = [np.linspace(lo, hi, n + 2)[1:-1] for (lo, hi), n in zip(smex.param_lim, [12, 12, 10, 8], strict=True)]
    lin_params = np.array(np.meshgrid(*lin_axes, indexing="ij")).reshape(4, -1).T
    lin_dict = smex.get_signal_batch(lin_params, acq)
    legacy_best_idx = [int(np.argmin(np.sum((lin_dict - s) ** 2, axis=1))) for s in sig_smex]
    legacy_mse = float(
        np.mean([np.sum((lin_dict[idx] - s) ** 2) for idx, s in zip(legacy_best_idx, sig_smex, strict=True)])
    )
    legacy_tex_err = float(np.mean(np.abs(lin_params[legacy_best_idx, 0] - gt_smex[:, 0])))

    # v2 log-spaced t_ex + Di>=De filtered dictionary (fewer points, much finer fast-exchange resolution!)
    v2_axes = [
        np.geomspace(lo, hi, n + 2)[1:-1] if name == "t_ex" else np.linspace(lo, hi, n + 2)[1:-1]
        for name, (lo, hi), n in zip(smex.param_names, smex.param_lim, smex.grid_search_nb_points, strict=True)
    ]
    v2_params = np.array(np.meshgrid(*v2_axes, indexing="ij")).reshape(4, -1).T
    v2_params = v2_params[v2_params[:, 1] >= v2_params[:, 2]]
    assert len(v2_params) < len(lin_params)  # Strictly smaller dictionary!
    v2_dict = smex.get_signal_batch(v2_params, acq)
    v2_best_idx = [int(np.argmin(np.sum((v2_dict - s) ** 2, axis=1))) for s in sig_smex]
    v2_mse = float(np.mean([np.sum((v2_dict[idx] - s) ** 2) for idx, s in zip(v2_best_idx, sig_smex, strict=True)]))
    v2_tex_err = float(np.mean(np.abs(v2_params[v2_best_idx, 0] - gt_smex[:, 0])))
    assert v2_mse < legacy_mse
    assert v2_tex_err < legacy_tex_err

    # Small-soma SANDI voxels (rs in [2, 5] um)
    sandi = Sandi()
    gt_sandi = np.array(
        [
            [2.5, 0.8, 0.5, 2.5, 0.30],
            [2.3, 0.9, 0.6, 4.0, 0.25],
        ],
        dtype=float,
    )
    sig_sandi = sandi.get_signal_batch(gt_sandi, acq)
    init_sandi = find_nls_initialization(
        sig_sandi, None, len(sig_sandi), acq, sandi, sandi.param_lim, sandi.grid_search_nb_points, seed=42
    )
    # Log-spaced rs must initialize small somas well below 7 um
    assert np.all(init_sandi[:, 3] < 7.0)
