import numpy as np
import pytest
import scipy.integrate

from graymatter_swissknife.models.NEXI import Nexi, NexiDot, NexiRiceMean, Smex, SmexRiceMean
from graymatter_swissknife.models.NEXI.functions.nexi_fast import (
    HAS_NUMBA,
    nexi_dot_fast_batch,
    nexi_dot_fast_signal,
    nexi_dot_fast_signal_and_jacobian,
    nexi_fast_batch,
    nexi_fast_signal,
    nexi_fast_signal_and_jacobian,
)
from graymatter_swissknife.models.NEXI.functions.scipy_nexi import M, M_jac
from graymatter_swissknife.models.NEXI.functions.scipy_nexi_dot import M_dot, M_dot_jac
from graymatter_swissknife.models.parameters.acq_parameters import AcquisitionParameters


@pytest.mark.parametrize("use_numba", [False, True])
def test_nexi_fast_matches_quad_vec_to_machine_precision(use_numba):
    """GL-32 NEXI signal & Jacobian match adaptive quad_vec to < 1e-14 / < 1e-13 up to b=25 ms/um^2."""
    if use_numba and not HAS_NUMBA:
        pytest.skip("numba not installed")

    b = np.array([0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 25.0], dtype=float)
    t = np.array([10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 100.0], dtype=float)
    rng = np.random.default_rng(12345)

    max_err_s = 0.0
    max_err_j = 0.0
    for _ in range(40):
        tex = float(10 ** rng.uniform(-0.5, 2.7))  # 0.3 to 500 ms
        Di = float(rng.uniform(0.1, 4.0))
        De = float(rng.uniform(0.05, 4.0))
        f = float(rng.uniform(0.01, 0.99))

        s_ref = scipy.integrate.quad_vec(
            lambda x, tex=tex, Di=Di, De=De, f=f: M(x, b, t, tex, Di, De, De, f), 0, 1, epsabs=1e-14
        )[0]
        j_ref = scipy.integrate.quad_vec(
            lambda x, tex=tex, Di=Di, De=De, f=f: M_jac(x, b, t, tex, Di, De, De, f), 0, 1, epsabs=1e-14
        )[0]

        s_fast = nexi_fast_signal(tex, Di, De, De, f, b, t, use_numba=use_numba)
        s_fast2, j_fast = nexi_fast_signal_and_jacobian(tex, Di, De, De, f, b, t, use_numba=use_numba)

        np.testing.assert_allclose(s_fast, s_fast2, rtol=1e-15, atol=1e-15)
        max_err_s = max(max_err_s, float(np.max(np.abs(s_fast - s_ref))))
        max_err_j = max(max_err_j, float(np.max(np.abs(j_fast - j_ref))))

    assert max_err_s < 1e-14, f"Signal error too large: {max_err_s:.3e}"
    assert max_err_j < 1e-13, f"Jacobian error too large: {max_err_j:.3e}"


@pytest.mark.parametrize("use_numba", [False, True])
def test_nexi_fast_batch_matches_scalar_to_machine_precision(use_numba):
    """Batched GL-32 NEXI matches single-point evaluation to machine precision."""
    if use_numba and not HAS_NUMBA:
        pytest.skip("numba not installed")

    b = np.array([1.0, 3.0, 6.0, 10.0, 1.0, 3.0, 6.0, 10.0], dtype=float)
    t = np.array([15.0, 15.0, 15.0, 15.0, 45.0, 45.0, 45.0, 45.0], dtype=float)
    params = np.array(
        [
            [0.0, 2.5, 0.8, 0.45],
            [5.0, 3.0, 0.6, 0.55],
            [25.0, 2.2, 0.9, 0.40],
            [120.0, 1.8, 0.7, 0.65],
        ],
        dtype=float,
    )
    batch = nexi_fast_batch(params, b, t, use_numba=use_numba)
    assert batch.shape == (4, len(b))
    for i in range(len(params)):
        p = params[i]
        ref = nexi_fast_signal(p[0], p[1], p[2], p[2], p[3], b, t, use_numba=use_numba)
        np.testing.assert_allclose(batch[i], ref, rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize("use_numba", [False, True])
def test_nexi_dot_fast_matches_quad_vec_to_machine_precision(use_numba):
    """GL-32 NEXI-Dot signal, Jacobian, and batch match quad_vec to machine precision."""
    if use_numba and not HAS_NUMBA:
        pytest.skip("numba not installed")

    b = np.array([1.0, 3.0, 6.0, 12.0, 20.0], dtype=float)
    t = np.array([15.0, 25.0, 35.0, 50.0, 70.0], dtype=float)
    tex, Di, De, f, f_dot = 22.0, 2.7, 0.85, 0.48, 0.08

    s_ref = scipy.integrate.quad_vec(lambda x: M_dot(x, b, t, tex, Di, De, De, f, f_dot), 0, 1, epsabs=1e-14)[0]
    j_ref = scipy.integrate.quad_vec(lambda x: M_dot_jac(x, b, t, tex, Di, De, De, f, f_dot), 0, 1, epsabs=1e-14)[0]

    s_fast = nexi_dot_fast_signal(tex, Di, De, De, f, f_dot, b, t, use_numba=use_numba)
    s_fast2, j_fast = nexi_dot_fast_signal_and_jacobian(tex, Di, De, De, f, f_dot, b, t, use_numba=use_numba)
    batch = nexi_dot_fast_batch(np.array([[tex, Di, De, f, f_dot]]), b, t, use_numba=use_numba)

    np.testing.assert_allclose(s_fast, s_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(s_fast2, s_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(j_fast, j_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(batch[0], s_ref, rtol=1e-14, atol=1e-14)


def test_get_mse_and_jacobian_exact_match():
    """Single-pass get_mse_and_jacobian matches separate get_signal + get_mse_jacobian to 1e-15."""
    b = np.array([1.0, 3.0, 6.0, 10.0, 1.0, 3.0, 6.0, 10.0], dtype=float)
    delta = np.array([20.0, 20.0, 20.0, 20.0, 45.0, 45.0, 45.0, 45.0], dtype=float)
    acq = AcquisitionParameters(b, delta, small_delta=10.0)

    cases = [
        (Nexi(), np.array([25.0, 2.5, 0.8, 0.45])),
        (NexiRiceMean(), np.array([25.0, 2.5, 0.8, 0.45, 0.02])),
        (Smex(), np.array([25.0, 2.5, 0.8, 0.45])),
        (SmexRiceMean(), np.array([25.0, 2.5, 0.8, 0.45, 0.02])),
    ]
    for model, params in cases:
        y_gt = model.get_signal(params, acq) + 0.015
        mse, grad = model.get_mse_and_jacobian(params, acq, y_gt)
        expected_mse = float(np.sum(np.square(model.get_signal(params, acq) - y_gt)))
        expected_grad = model.get_mse_jacobian(params, acq, y_gt)
        assert mse == pytest.approx(expected_mse, rel=1e-14, abs=1e-15)
        np.testing.assert_allclose(grad, expected_grad, rtol=1e-14, atol=1e-15)

    # Also verify NexiDot.get_signal_batch
    nd = NexiDot()
    p_nd = np.array([[25.0, 2.5, 0.8, 0.45, 0.05]])
    np.testing.assert_allclose(nd.get_signal_batch(p_nd, acq)[0], nd.get_signal(p_nd[0], acq), rtol=1e-15, atol=1e-15)
