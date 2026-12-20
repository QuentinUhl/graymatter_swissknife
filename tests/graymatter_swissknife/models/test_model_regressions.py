import pathlib
import tomllib
import numpy as np
import pytest

from graymatter_swissknife.estimate_model import _build_arg_parser as build_est_parser
from graymatter_swissknife.estimate_model_noiseless import _build_arg_parser as build_noiseless_parser
from graymatter_swissknife.estimate_model_preinitialized import _build_arg_parser as build_preinit_parser
from graymatter_swissknife.models.NEXI import (
    Nexi,
    NexiDot,
    NexiDotRiceMean,
    NexiFoldedNormal,
    NexiRiceMean,
    Smex,
    SmexLegacy,
    SmexRiceMean,
    SmexRiceMeanLegacy,
)
from graymatter_swissknife.models.NEXI.functions.scipy_nexi_dot import nexi_dot_jacobian, nexi_dot_signal
from graymatter_swissknife.models.SANDI import Sandi, SandiRiceMean
from graymatter_swissknife.models.SANDIX import Sandix, SandixRiceMean
from graymatter_swissknife.models.parameters.acq_parameters import AcquisitionParameters
from graymatter_swissknife.models.struct_functions.scipy_cylinder import (
    cylinder_perpendicular_jacobian,
    cylinder_perpendicular_signal,
)
from graymatter_swissknife.models.struct_functions.scipy_sphere import (
    moving_d0_sphere_jacobian,
    sphere_jacobian,
    sphere_murdaycotts,
)
from graymatter_swissknife.xgboost.xgboost_powered_nls import xgboost_powered_nls_loop_verified


def test_sandix_ricemean_constr_on_diffusivities():
    """SandixRiceMean must swap Di/De (indices 1 and 2), never t_ex/Di (0 and 1)."""
    # 1D case: t_ex=1.5 < Di=2.5 AND Di=0.5 < De=2.0
    p1 = np.array([1.5, 0.5, 2.0, 0.4, 8.0, 0.2, 0.02], dtype=float)
    out1 = SandixRiceMean.constr_on_diffusivities(p1.copy())
    assert out1[0] == pytest.approx(1.5)  # t_ex untouched
    assert out1[1] == pytest.approx(2.0)  # Di = max(0.5, 2.0)
    assert out1[2] == pytest.approx(0.5)  # De = min(0.5, 2.0)

    # 2D case including t_ex < Di with valid Di > De
    p2 = np.array(
        [
            [1.2, 2.8, 0.9, 0.5, 7.0, 0.2, 0.01],  # t_ex < Di, Di > De -> must remain unchanged
            [20.0, 0.7, 2.4, 0.4, 9.0, 0.15, 0.02],  # Di < De -> swap indices 1 and 2 only
        ],
        dtype=float,
    )
    out2 = SandixRiceMean.constr_on_diffusivities(p2.copy())
    np.testing.assert_allclose(out2[0], p2[0])
    assert out2[1, 0] == pytest.approx(20.0)
    assert out2[1, 1] == pytest.approx(2.4)
    assert out2[1, 2] == pytest.approx(0.7)


def test_classic_limits_not_mutated_across_instances():
    """Modifying param_lim on an instance must not mutate cls.classic_limits."""
    model_classes = [
        Nexi,
        NexiRiceMean,
        NexiDot,
        NexiDotRiceMean,
        NexiFoldedNormal,
        Smex,
        SmexRiceMean,
        SmexLegacy,
        SmexRiceMeanLegacy,
        Sandi,
        SandiRiceMean,
        Sandix,
        SandixRiceMean,
    ]
    for cls in model_classes:
        original = np.array(cls.classic_limits, dtype=float, copy=True)
        inst = cls()
        inst.param_lim[0] = [12.34, 56.78]
        np.testing.assert_allclose(cls.classic_limits, original)
        fresh = cls()
        np.testing.assert_allclose(fresh.param_lim, original)


def test_sphere_and_cylinder_accept_array_small_delta():
    """sphere_* and cylinder_* must work when small_delta is a 1D or 2D array."""
    b_1d = np.array([1.0, 3.0, 6.0, 10.0])
    big_delta_1d = np.array([25.0, 25.0, 45.0, 45.0])
    small_delta_scalar = 10.0
    small_delta_1d = np.full_like(big_delta_1d, small_delta_scalar)

    s_scalar = sphere_murdaycotts(7.0, 3.0, b_1d, big_delta_1d, small_delta_scalar)
    s_arr = sphere_murdaycotts(7.0, 3.0, b_1d, big_delta_1d, small_delta_1d)
    np.testing.assert_allclose(s_arr, s_scalar, rtol=1e-12, atol=1e-12)

    sj_scalar, j_scalar = sphere_jacobian(7.0, 3.0, b_1d, big_delta_1d, small_delta_scalar)
    sj_arr, j_arr = sphere_jacobian(7.0, 3.0, b_1d, big_delta_1d, small_delta_1d)
    np.testing.assert_allclose(sj_arr, sj_scalar, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(j_arr, j_scalar, rtol=1e-12, atol=1e-12)

    sm_scalar, jr_scalar, jd_scalar = moving_d0_sphere_jacobian(7.0, 3.0, b_1d, big_delta_1d, small_delta_scalar)
    sm_arr, jr_arr, jd_arr = moving_d0_sphere_jacobian(7.0, 3.0, b_1d, big_delta_1d, small_delta_1d)
    np.testing.assert_allclose(sm_arr, sm_scalar, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jr_arr, jr_scalar, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jd_arr, jd_scalar, rtol=1e-12, atol=1e-12)

    c_scalar = cylinder_perpendicular_signal(4.0, 2.0, b_1d, big_delta_1d, small_delta_scalar)
    c_arr = cylinder_perpendicular_signal(4.0, 2.0, b_1d, big_delta_1d, small_delta_1d)
    np.testing.assert_allclose(c_arr, c_scalar, rtol=1e-12, atol=1e-12)

    cj_scalar, cjac_scalar = cylinder_perpendicular_jacobian(4.0, 2.0, b_1d, big_delta_1d, small_delta_scalar)
    cj_arr, cjac_arr = cylinder_perpendicular_jacobian(4.0, 2.0, b_1d, big_delta_1d, small_delta_1d)
    np.testing.assert_allclose(cj_arr, cj_scalar, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cjac_arr, cjac_scalar, rtol=1e-12, atol=1e-12)


def test_sandi_2d_jacobian_matches_finite_diff():
    """SANDI Jacobian must preserve 2D protocol axis order (M, N, 5) and match finite differences."""
    b_2d, d_2d = np.meshgrid(np.array([1.0, 3.0, 6.0, 10.0]), np.array([25.0, 45.0]), indexing='ij')
    acq_2d = AcquisitionParameters(b_2d, d_2d, small_delta=10.0)
    params = np.array([2.4, 0.8, 0.55, 7.5, 0.25], dtype=float)

    model = Sandi()
    sig = model.get_signal(params, acq_2d)
    jac = model.get_jacobian(params, acq_2d)
    assert sig.shape == (4, 2)
    assert jac.shape == (4, 2, 5)

    eps = 1e-6
    for k in range(5):
        dp = np.zeros(5)
        dp[k] = eps
        fd = (model.get_signal(params + dp, acq_2d) - model.get_signal(params - dp, acq_2d)) / (2 * eps)
        np.testing.assert_allclose(jac[..., k], fd, rtol=1e-5, atol=1e-6)

    # Also verify get_mse_jacobian works cleanly on 2D protocol
    y_gt = sig + 0.01
    mse_jac = model.get_mse_jacobian(params, acq_2d, y_gt)
    assert mse_jac.shape == (5,)
    expected_mse_jac = np.sum(2.0 * jac * (sig - y_gt)[..., None], axis=(0, 1))
    np.testing.assert_allclose(mse_jac, expected_mse_jac, rtol=1e-12, atol=1e-12)


def test_sandix_and_sandix_ricemean_jacobians_match_finite_diff():
    """SANDIX and SANDIX Rice Mean Jacobians match central finite differences."""
    b = np.array([1.0, 3.0, 6.0, 10.0, 1.0, 3.0, 6.0, 10.0])
    delta = np.array([20.0, 20.0, 20.0, 20.0, 45.0, 45.0, 45.0, 45.0])
    acq = AcquisitionParameters(b, delta, small_delta=9.0)

    params = np.array([22.0, 2.6, 0.85, 0.52, 8.0, 0.22], dtype=float)
    model = Sandix()
    jac = model.get_jacobian(params, acq)
    assert jac.shape == (len(b), 6)

    eps = 1e-6
    for k in range(6):
        dp = np.zeros(6)
        dp[k] = eps
        fd = (model.get_signal(params + dp, acq) - model.get_signal(params - dp, acq)) / (2 * eps)
        np.testing.assert_allclose(jac[:, k], fd, rtol=1e-5, atol=1e-6)

    params_rm = np.append(params, 0.025)
    model_rm = SandixRiceMean()
    jac_rm = model_rm.get_jacobian(params_rm, acq)
    assert jac_rm.shape == (len(b), 7)
    for k in range(6):
        dp = np.zeros(7)
        dp[k] = eps
        fd = (model_rm.get_signal(params_rm + dp, acq) - model_rm.get_signal(params_rm - dp, acq)) / (2 * eps)
        np.testing.assert_allclose(jac_rm[:, k], fd, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(jac_rm[:, 6], 0.0)


def test_nexi_dot_jacobian_tex_zero_and_nonzero():
    """nexi_dot_jacobian must not raise IndexError at tex == 0 and must match FD for tex > 0."""
    b = np.array([1.0, 3.0, 6.0, 10.0])
    t = np.array([20.0, 20.0, 40.0, 40.0])

    jac0 = nexi_dot_jacobian(0.0, 2.5, 0.8, 0.8, 0.45, 0.05, b, t)
    assert jac0.shape == (4, 5)
    assert np.all(np.isfinite(jac0))
    np.testing.assert_allclose(jac0[:, 4], 0.0)

    p = np.array([25.0, 2.5, 0.8, 0.45, 0.05], dtype=float)
    jac = nexi_dot_jacobian(p[0], p[1], p[2], p[2], p[3], p[4], b, t)
    eps = 1e-6
    for k in range(5):
        dp = np.zeros(5)
        dp[k] = eps
        p_plus = p + dp
        p_minus = p - dp
        fd = (
            nexi_dot_signal(p_plus[0], p_plus[1], p_plus[2], p_plus[2], p_plus[3], p_plus[4], b, t)
            - nexi_dot_signal(p_minus[0], p_minus[1], p_minus[2], p_minus[2], p_minus[3], p_minus[4], b, t)
        ) / (2 * eps)
        np.testing.assert_allclose(jac[:, k], fd, rtol=1e-5, atol=1e-6)


def test_xgboost_powered_nls_border_retry_does_not_crash():
    """Border-touch retry in xgboost_powered_nls_loop_verified must not crash when max_nls_verif > 1."""

    class _DummyForwardModel:
        def predict(self, x):
            x = np.asarray(x, dtype=float)
            # Linear surrogate whose minimum for target > 1 lies on the upper border x=1
            return np.column_stack([x[:, 0], x[:, 1], 0.5 * (x[:, 2] + x[:, 3])])

    dummy = _DummyForwardModel()
    bounds = np.array([[0.0, 1.0]] * 4)
    target = np.array([1.2, 0.5, 0.5])  # Forces param 0 to hit upper bound 1.0

    np.random.seed(7)
    x_sol, x_0, failed = xgboost_powered_nls_loop_verified(
        dummy, target, Nexi(), bounds, initial_gt=np.array([0.4, 0.4, 0.4, 0.4]), max_nls_verif=3
    )
    assert x_sol.shape == (4,)
    assert x_0.shape == (4,)
    assert failed == 1
    assert np.isclose(x_sol[0], 1.0, atol=1e-3)

    x_sol_rm, x_0_rm, failed_rm = xgboost_powered_nls_loop_verified(
        dummy,
        target,
        NexiRiceMean(),
        bounds,
        initial_gt=np.array([0.4, 0.4, 0.4, 0.4, 0.02]),
        max_nls_verif=3,
    )
    assert x_sol_rm.shape == (4,)
    assert x_0_rm.shape == (4,)
    assert failed_rm == 1


def test_cli_arg_parsers_and_bool_parsing():
    """CLI parsers expose model_name, nls_optimizer, and proper boolean flags."""
    args_est = build_est_parser().parse_args(
        [
            "Smex",
            "dwi.nii.gz",
            "dwi.bval",
            "dwi.delta",
            "noise.nii.gz",
            "out_dir",
            "--small_delta",
            "10.0",
            "--nls_optimizer",
            "trf",
            "--compute_error",
            "False",
            "--save_nls_initialization",
            "true",
        ]
    )
    assert args_est.model_name == "Smex"
    assert args_est.nls_optimizer == "trf"
    assert args_est.compute_error is False
    assert args_est.save_nls_initialization is True

    args_nl = build_noiseless_parser().parse_args(
        ["Smex", "dwi.nii.gz", "dwi.bval", "dwi.delta", "out_dir", "--compute_error", "0", "--nls_optimizer", "lm"]
    )
    assert args_nl.model_name == "Smex"
    assert args_nl.nls_optimizer == "lm"
    assert args_nl.compute_error is False

    args_pre = build_preinit_parser().parse_args(
        ["Smex", "dwi.nii.gz", "dwi.bval", "dwi.delta", "noise.nii.gz", "out_dir", "--nls_optimizer", "trf"]
    )
    assert args_pre.model_name == "Smex"
    assert args_pre.nls_optimizer == "trf"


def test_pyproject_toml_valid_metadata():
    """pyproject.toml has valid [project] metadata and [project.optional-dependencies]."""
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    with open(repo_root / "pyproject.toml", "rb") as f:
        cfg = tomllib.load(f)

    proj = cfg["project"]
    for key in (
        "name",
        "description",
        "keywords",
        "authors",
        "classifiers",
        "dependencies",
        "optional-dependencies",
        "scripts",
    ):
        assert key in proj, f"Missing '{key}' in [project]"
    assert "numba" in proj["optional-dependencies"]["fast"]
    assert set(proj["optional-dependencies"].keys()) == {"fast", "ml", "all", "dev", "docs"}
    for tool in ("pre-commit", "ruff", "mypy", "pytest"):
        assert any(dep.startswith(tool) for dep in proj["optional-dependencies"]["dev"])
    assert any(dep.startswith("mkdocs-material") for dep in proj["optional-dependencies"]["docs"])
    for dep in ("xgboost", "scikit-learn", "matplotlib"):
        assert dep in proj["optional-dependencies"]["ml"]
    for script in ("gmsk", "gmsk-estimate", "gmsk-estimate-noiseless", "gmsk-powder-average"):
        assert script in proj["scripts"]
    assert "mypy" in cfg["tool"]
    assert "lint" in cfg["tool"]["ruff"]
    assert (repo_root / ".pre-commit-config.yaml").is_file()
    assert (repo_root / "mkdocs.yml").is_file()
    assert (repo_root / "src" / "graymatter_swissknife" / "py.typed").is_file()
    for dep in ("numpy", "scipy", "nibabel", "tqdm", "joblib"):
        assert dep in proj["dependencies"]


def test_sandi_and_sandix_batch_and_single_pass_mse_jacobian():
    """SANDI & SANDIX batch evaluation and single-pass get_mse_and_jacobian match scalar calls to 1e-14."""
    b = np.array([1.0, 3.0, 6.0, 10.0, 1.0, 3.0, 6.0, 10.0], dtype=float)
    delta = np.array([20.0, 20.0, 20.0, 20.0, 45.0, 45.0, 45.0, 45.0], dtype=float)
    sdelta = np.array([6.0, 6.0, 6.0, 6.0, 12.0, 12.0, 12.0, 12.0], dtype=float)
    acq = AcquisitionParameters(b, delta, small_delta=sdelta)

    # Batch SANDI (including repeated radii to test unique_r caching)
    p_sandi = np.array(
        [
            [2.5, 0.8, 0.50, 7.0, 0.25],
            [2.2, 0.9, 0.45, 7.0, 0.30],
            [2.8, 0.7, 0.60, 11.0, 0.20],
        ],
        dtype=float,
    )
    batch_s = Sandi.get_signal_batch(p_sandi, acq)
    for i in range(len(p_sandi)):
        np.testing.assert_allclose(batch_s[i], Sandi.get_signal(p_sandi[i], acq), rtol=1e-14, atol=1e-14)

    # Batch SANDIX
    p_sandix = np.array(
        [
            [20.0, 2.5, 0.8, 0.55, 7.0, 0.25],
            [45.0, 2.2, 0.9, 0.50, 7.0, 0.20],
            [12.0, 2.8, 0.7, 0.60, 11.0, 0.30],
        ],
        dtype=float,
    )
    batch_sx = Sandix.get_signal_batch(p_sandix, acq)
    for i in range(len(p_sandix)):
        np.testing.assert_allclose(batch_sx[i], Sandix.get_signal(p_sandix[i], acq), rtol=1e-14, atol=1e-14)

    # Single-pass get_mse_and_jacobian for Sandi, SandiRiceMean, Sandix, SandixRiceMean
    for model, params in [
        (Sandi(), p_sandi[0]),
        (SandiRiceMean(), np.append(p_sandi[0], 0.02)),
        (Sandix(), p_sandix[0]),
        (SandixRiceMean(), np.append(p_sandix[0], 0.02)),
    ]:
        y = model.get_signal(params, acq) + 0.01
        mse, grad = model.get_mse_and_jacobian(params, acq, y)
        expected_mse = float(np.sum(np.square(model.get_signal(params, acq) - y)))
        expected_grad = model.get_mse_jacobian(params, acq, y)
        assert mse == pytest.approx(expected_mse, rel=1e-14, abs=1e-15)
        np.testing.assert_allclose(grad, expected_grad, rtol=1e-14, atol=1e-15)


def test_rician_lut_argmin_matches_exact_hyp1f1():
    """Fused cubic-Hermite Rician dictionary lookup matches exact hyp1f1 argmin (Numba and NumPy)."""
    from graymatter_swissknife.nls.gridsearch import (
        HAS_NUMBA,
        _rician_argmin_batch,
        least_square_argmin_rician_corrected,
    )

    rng = np.random.default_rng(77)
    sig_dict = rng.uniform(0.02, 0.98, size=(1200, 10))
    params = rng.uniform(0.1, 10.0, size=(1200, 4))
    signals = rng.uniform(0.02, 0.98, size=(15, 10))
    sigmas = rng.uniform(0.005, 0.08, size=(15,))

    ref = np.array(
        [least_square_argmin_rician_corrected(signals[i], sigmas[i], sig_dict, params, 1) for i in range(15)]
    )
    res_np = _rician_argmin_batch(signals, sigmas, sig_dict, params, use_numba=False)
    np.testing.assert_array_equal(res_np, ref)
    if HAS_NUMBA:
        res_nb = _rician_argmin_batch(signals, sigmas, sig_dict, params, use_numba=True)
        np.testing.assert_array_equal(res_nb, ref)


def test_noiseless_numba_argmin_and_optimized_grid_bounds():
    """Fused Numba noiseless argmin matches BLAS fallback, and log-spaced grid stays within bounds."""
    from graymatter_swissknife.nls.gridsearch import HAS_NUMBA, _noiseless_argmin_batch, find_nls_initialization

    rng = np.random.default_rng(19)
    sig_dict = rng.uniform(0.02, 0.98, size=(1200, 10))
    params = rng.uniform(0.1, 10.0, size=(1200, 4))
    signals = rng.uniform(0.02, 0.98, size=(20, 10))

    res_blas = _noiseless_argmin_batch(signals, sig_dict, params, use_numba=False)
    if HAS_NUMBA:
        res_nb = _noiseless_argmin_batch(signals, sig_dict, params, use_numba=True)
        np.testing.assert_array_equal(res_nb, res_blas)

    # Verify find_nls_initialization stays strictly within bounds (including log-sampled t_ex & rs)
    b = np.array([1.0, 3.0, 6.0, 10.0, 1.0, 3.0, 6.0, 10.0], dtype=float)
    delta = np.array([20.0, 20.0, 20.0, 20.0, 45.0, 45.0, 45.0, 45.0], dtype=float)
    acq = AcquisitionParameters(b, delta, small_delta=5.0)
    model = Smex()
    gt = np.array([3.5, 2.6, 0.8, 0.45])  # Fast exchange < 10 ms!
    sig = np.tile(model.get_signal(gt, acq), (4, 1))
    np.random.seed(0)
    init = find_nls_initialization(sig, None, 4, acq, model, model.param_lim, model.grid_search_nb_points)
    for k in range(model.n_params):
        assert np.all(init[:, k] >= model.param_lim[k][0])
        assert np.all(init[:, k] <= model.param_lim[k][1])
    # Log-spaced grid must initialize fast-exchange voxel well below 10 ms!
    assert np.all(init[:, 0] < 8.0)


def test_rice_mean_and_jacobian_hermite_lut_matches_hyp1f1():
    """Shared Hermite LUT rice_mean & rice_mean_and_jacobian match exact hyp1f1 to < 5e-12 (1D & 2D)."""
    from scipy.special import hyp1f1
    from graymatter_swissknife.models.noise.rice_mean import rice_mean, rice_mean_and_jacobian

    u = np.concatenate([np.linspace(0.0, 26.0, 2000), np.geomspace(26.0, 400.0, 400)])
    sigma = 0.04
    nu = u * sigma
    x = -0.5 * u * u
    ref_mu = np.sqrt(np.pi / 2.0) * sigma * hyp1f1(-0.5, 1.0, x)
    ref_gp = np.sqrt(np.pi / 2.0) * 0.5 * u * hyp1f1(0.5, 2.0, x)

    np.testing.assert_allclose(rice_mean(nu, sigma), ref_mu, rtol=5e-12, atol=1e-14)
    dnu = np.column_stack([np.ones_like(nu), 2.5 * np.ones_like(nu)])
    mu, jac = rice_mean_and_jacobian(nu, sigma, dnu)
    np.testing.assert_allclose(mu, ref_mu, rtol=5e-12, atol=1e-14)
    np.testing.assert_allclose(jac[:, 0], ref_gp, rtol=5e-12, atol=5e-12)
    np.testing.assert_allclose(jac[:, 1], 2.5 * ref_gp, rtol=5e-12, atol=1e-11)
    np.testing.assert_allclose(jac[:, 2], 0.0)

    # 2D protocol shape (n_b, n_td)
    nu_2d = np.array([[0.8, 0.5], [0.3, 0.1]])
    dnu_2d = np.ones((2, 2, 4))
    mu_2d, jac_2d = rice_mean_and_jacobian(nu_2d, 0.05, dnu_2d)
    assert mu_2d.shape == (2, 2)
    assert jac_2d.shape == (2, 2, 5)
    np.testing.assert_allclose(jac_2d[..., -1], 0.0)


def test_chunked_nls_and_seed_reproducibility():
    """Chunked nls_parallel + gridsearch with fixed seed are bit-for-bit identical across n_cores."""
    from graymatter_swissknife.nls.gridsearch import find_nls_initialization
    from graymatter_swissknife.nls.nls import nls_parallel

    b = np.array([1.0, 3.0, 6.0, 10.0, 1.0, 3.0, 6.0, 10.0], dtype=float)
    delta = np.array([20.0, 20.0, 20.0, 20.0, 45.0, 45.0, 45.0, 45.0], dtype=float)
    acq = AcquisitionParameters(b, delta, small_delta=5.0)
    model = Smex()
    rng = np.random.default_rng(123)
    # 40 voxels (> 32 threshold) to exercise multi-process chunked parallel path
    n_vox = 40
    gts = np.column_stack(
        [
            rng.uniform(5.0, 60.0, n_vox),
            rng.uniform(1.8, 3.0, n_vox),
            rng.uniform(0.5, 1.2, n_vox),
            rng.uniform(0.25, 0.70, n_vox),
        ]
    )
    sigs = np.clip(model.get_signal_batch(gts, acq) + rng.normal(0.0, 0.005, size=(n_vox, len(b))), 0.0, 1.0)

    init1 = find_nls_initialization(sigs, None, n_vox, acq, model, model.param_lim, [6, 5, 4, 4], seed=42)
    init2 = find_nls_initialization(sigs, None, n_vox, acq, model, model.param_lim, [6, 5, 4, 4], seed=42)
    np.testing.assert_array_equal(init1, init2)

    sol_1c, x0_1c = nls_parallel(
        sigs, n_vox, model, acq, model.param_lim, max_nls_verif=2, initial_gt=init1, n_cores=1, seed=99
    )
    sol_2c, x0_2c = nls_parallel(
        sigs, n_vox, model, acq, model.param_lim, max_nls_verif=2, initial_gt=init2, n_cores=2, seed=99
    )
    np.testing.assert_array_equal(sol_1c, sol_2c)
    np.testing.assert_array_equal(x0_1c, x0_2c)


def test_clean_bvalues_and_exact_powder_average(tmp_path):
    """clean_bvalues snaps jittered s/mm² shells into a clean .bval file; powder_average stays exact."""
    import nibabel as nib
    from graymatter_swissknife.powderaverage.powderaverage import clean_bvalues, normalize_sigma, powder_average

    # Synthetic 2x2x2 volume with s/mm² jittered b-values: b0={0, 5}, b1={995, 1005}, b2={2990, 3010}
    bvals = np.array([0.0, 5.0, 995.0, 1005.0, 2990.0, 3010.0], dtype=float)
    deltas = np.full(6, 20.0, dtype=float)
    dwi = np.zeros((2, 2, 2, 6), dtype=float)
    dwi[..., 0] = 100.0
    dwi[..., 1] = 100.0
    dwi[..., 2] = 60.0
    dwi[..., 3] = 60.0
    dwi[..., 4] = 20.0
    dwi[..., 5] = 20.0
    noisemap = np.full((2, 2, 2), 2.0, dtype=float)

    dwi_p = str(tmp_path / "dwi.nii.gz")
    bval_p = str(tmp_path / "dwi.bval")
    clean_bval_p = str(tmp_path / "dwi_clean.bval")
    delta_p = str(tmp_path / "dwi.delta")
    noise_p = str(tmp_path / "noise.nii.gz")
    out_raw = tmp_path / "out_raw"
    out_raw.mkdir(exist_ok=True)
    out_clean = tmp_path / "out_clean"
    out_clean.mkdir(exist_ok=True)
    nib.save(nib.Nifti1Image(dwi, np.eye(4)), dwi_p)
    nib.save(nib.Nifti1Image(noisemap, np.eye(4)), noise_p)
    np.savetxt(bval_p, bvals)
    np.savetxt(delta_p, deltas)

    # Raw powder_average does NOT silently merge jittered shells (still auto-converts s/mm² with warning)
    with pytest.warns(UserWarning, match="s/mm"):
        _, pa_b_raw_path, _, _ = powder_average(dwi_p, bval_p, delta_p, None, str(out_raw))
    assert len(np.loadtxt(pa_b_raw_path)) == 5  # 0.005, 0.995, 1.005, 2.990, 3.010 kept distinct!

    # Explicit clean_bvalues converts s/mm² -> ms/µm², snaps 5 -> 0, and groups shells cleanly
    with pytest.warns(UserWarning, match="s/mm"):
        clean_bvalues(bval_p, clean_bval_p, b0_threshold=0.01, b_tol=0.05)
    np.testing.assert_allclose(np.loadtxt(clean_bval_p), [0.0, 0.0, 1.0, 1.0, 3.0, 3.0], atol=1e-4)

    # Cleaned bvals feed seamlessly into exact powder_average and normalize_sigma (no warnings!)
    pa_path, pa_b_path, _, _ = powder_average(dwi_p, clean_bval_p, delta_p, None, str(out_clean))
    pa_b = np.loadtxt(pa_b_path)
    pa_img = nib.load(pa_path).get_fdata()
    assert pa_b.shape == (2,)
    np.testing.assert_allclose(pa_b, [1.0, 3.0], atol=1e-3)
    np.testing.assert_allclose(pa_img[..., 0], 0.6, atol=1e-6)
    np.testing.assert_allclose(pa_img[..., 1], 0.2, atol=1e-6)

    sig_path = normalize_sigma(dwi_p, noise_p, clean_bval_p, str(out_clean))
    np.testing.assert_allclose(nib.load(sig_path).get_fdata(), 0.02, atol=1e-6)


def test_cli_dispatcher_and_new_flags(tmp_path):
    """Unified `gmsk` dispatcher (`--version`, `--help`, `clean-bvals`) and `--seed` flag work cleanly."""
    from graymatter_swissknife.__main__ import main as gmsk_main

    assert gmsk_main(["--version"]) == 0
    assert gmsk_main(["--help"]) == 0
    assert gmsk_main(["unknown-cmd"]) == 2

    in_b = tmp_path / "in.bval"
    out_b = tmp_path / "out.bval"
    np.savetxt(in_b, [0.0, 0.005, 0.995, 1.005])
    assert gmsk_main(["clean-bvals", str(in_b), str(out_b), "--b0_threshold", "0.01", "--b_tol", "0.05"]) == 0
    np.testing.assert_allclose(np.loadtxt(out_b), [0.0, 0.0, 1.0, 1.0], atol=1e-4)

    args = build_est_parser().parse_args(
        ["Smex", "dwi.nii.gz", "dwi.bval", "dwi.delta", "noise.nii.gz", "out_dir", "--seed", "42"]
    )
    assert args.seed == 42


def test_sphere_numba_and_numpy_exact_match():
    """Fused Numba and pure-NumPy Murday-Cotts sphere kernels match to < 1e-14 (including b=0 and 2D)."""
    from graymatter_swissknife.models.struct_functions.scipy_sphere import HAS_NUMBA

    b_1d = np.array([0.0, 1.0, 3.0, 6.0, 10.0], dtype=float)
    bd_1d = np.array([20.0, 20.0, 20.0, 45.0, 45.0], dtype=float)
    sd_1d = np.array([5.0, 5.0, 8.0, 12.0, 16.5], dtype=float)

    for r in (2.5, 8.5, 22.0):
        s_np = sphere_murdaycotts(r, 3.0, b_1d, bd_1d, sd_1d, use_numba=False)
        sj_np, j_np = sphere_jacobian(r, 3.0, b_1d, bd_1d, sd_1d, use_numba=False)
        sm_np, jr_np, jd_np = moving_d0_sphere_jacobian(r, 3.0, b_1d, bd_1d, sd_1d, use_numba=False)
        assert s_np[0] == pytest.approx(1.0)
        assert j_np[0] == pytest.approx(0.0)
        np.testing.assert_allclose(sj_np, s_np, rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(sm_np, s_np, rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(jr_np, j_np, rtol=1e-14, atol=1e-15)

        if HAS_NUMBA:
            s_nb = sphere_murdaycotts(r, 3.0, b_1d, bd_1d, sd_1d, use_numba=True)
            sj_nb, j_nb = sphere_jacobian(r, 3.0, b_1d, bd_1d, sd_1d, use_numba=True)
            sm_nb, jr_nb, jd_nb = moving_d0_sphere_jacobian(r, 3.0, b_1d, bd_1d, sd_1d, use_numba=True)
            np.testing.assert_allclose(s_nb, s_np, rtol=1e-14, atol=1e-15)
            np.testing.assert_allclose(sj_nb, sj_np, rtol=1e-14, atol=1e-15)
            np.testing.assert_allclose(j_nb, j_np, rtol=1e-14, atol=1e-15)
            np.testing.assert_allclose(sm_nb, sm_np, rtol=1e-14, atol=1e-15)
            np.testing.assert_allclose(jr_nb, jr_np, rtol=1e-14, atol=1e-15)
            np.testing.assert_allclose(jd_nb, jd_np, rtol=1e-14, atol=1e-15)

    # Scalar & 2D shapes
    s_sc, j_sc = sphere_jacobian(7.0, 3.0, 5.0, 30.0, 10.0)
    assert np.isscalar(s_sc) and np.isscalar(j_sc)
    b_2d = np.array([[1.0, 5.0], [2.5, 10.0]])
    bd_2d = np.array([[20.0, 20.0], [45.0, 45.0]])
    s2, j2 = sphere_jacobian(7.0, 3.0, b_2d, bd_2d, 5.0)
    assert s2.shape == (2, 2) and j2.shape == (2, 2)
