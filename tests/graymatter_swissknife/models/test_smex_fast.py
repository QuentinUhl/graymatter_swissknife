import numpy as np
import pytest

from graymatter_swissknife.models.find_model import find_model
from graymatter_swissknife.models.NEXI import (
    Nexi,
    Smex,
    SmexLegacy,
    SmexRiceMean,
    SmexRiceMeanLegacy,
)
from graymatter_swissknife.models.NEXI.functions import scipy_smex_legacy
from graymatter_swissknife.models.NEXI.functions.scipy_nexi import nexi_signal
from graymatter_swissknife.models.NEXI.functions.smex_fast import (
    HAS_NUMBA,
    smex_fast_batch,
    smex_fast_signal,
    smex_fast_signal_and_jacobian,
)
from graymatter_swissknife.models.SANDIX import Sandix
from graymatter_swissknife.models.parameters.acq_parameters import AcquisitionParameters
from graymatter_swissknife.nls.nls import nls_loop, nls_loop_verified


@pytest.mark.parametrize("use_numba", [False, True] if HAS_NUMBA else [False])
def test_smex_fast_matches_legacy_signal(use_numba):
    """Verify fast SMEX-2 matches original scipy_smex_legacy across wide parameters (1D and 2D grids)."""
    b_1d = np.array([1.0, 2.5, 5.0, 7.5, 10.0, 1.0, 2.5, 5.0, 10.0])
    Dl_1d = np.array([20.0, 20.0, 20.0, 20.0, 20.0, 45.0, 45.0, 45.0, 45.0])
    dl = 9.0

    rng = np.random.default_rng(123)
    for _ in range(15):
        tex = float(10.0 ** rng.uniform(0.3, 2.1))
        Di = float(rng.uniform(0.6, 3.2))
        De = float(rng.uniform(0.3, min(Di, 2.5)))
        f = float(rng.uniform(0.15, 0.85))

        s_fast = smex_fast_signal(tex, Di, De, f, b_1d, Dl_1d, dl, use_numba=use_numba)
        s_leg = scipy_smex_legacy.smex_signal(tex, Di, De, f, b_1d, Dl_1d, dl)
        assert np.max(np.abs(s_fast - s_leg)) < 2e-5

    # Also test 2D broadcastable mesh (legacy only supports 1D, so compare elementwise against flattened legacy)
    b_2d, Dl_2d = np.meshgrid([1.0, 3.0, 6.0], [20.0, 45.0], indexing="ij")
    s_fast_2d = smex_fast_signal(25.0, 2.3, 0.85, 0.45, b_2d, Dl_2d, 16.5, use_numba=use_numba)
    s_leg_flat = scipy_smex_legacy.smex_signal(25.0, 2.3, 0.85, 0.45, b_2d.ravel(), Dl_2d.ravel(), 16.5)
    assert s_fast_2d.shape == b_2d.shape
    assert np.max(np.abs(s_fast_2d.ravel() - s_leg_flat)) < 2e-5


@pytest.mark.parametrize("use_numba", [False, True] if HAS_NUMBA else [False])
def test_smex_fast_narrow_pulse_limit_matches_nexi(use_numba):
    """At small_delta = 0, SMEX-2 must recover analytical NEXI to near machine precision."""
    b = np.array([1.0, 2.5, 5.0, 10.0, 1.0, 5.0, 10.0])
    Dl = np.array([15.0, 15.0, 15.0, 15.0, 45.0, 45.0, 45.0])
    s_smex0 = smex_fast_signal(22.0, 2.4, 0.85, 0.48, b, Dl, 0.0, use_numba=use_numba)
    s_nexi = nexi_signal(22.0, 2.4, 0.85, 0.85, 0.48, b, Dl)
    assert np.max(np.abs(s_smex0 - s_nexi)) < 1e-13


@pytest.mark.parametrize("use_numba", [False, True] if HAS_NUMBA else [False])
def test_smex_fast_frechet_jacobian_matches_finite_diff(use_numba):
    """Verify exact analytical Frechet Jacobian against central finite differences (including high b*Di)."""
    b = np.array([1.0, 2.5, 5.0, 7.5, 12.5, 1.0, 5.0, 12.5])
    Dl = np.array([15.0, 15.0, 15.0, 20.0, 45.0, 45.0, 45.0, 45.0])
    dl = 12.0
    p = np.array([18.0, 2.8, 0.82, 0.44])

    S, J = smex_fast_signal_and_jacobian(p[0], p[1], p[2], p[3], b, Dl, dl, use_numba=use_numba)
    J_fd = np.empty_like(J)
    eps = np.array([1e-4, 1e-5, 1e-5, 1e-5])
    for k in range(4):
        pp, pm = p.copy(), p.copy()
        pp[k] += eps[k]
        pm[k] -= eps[k]
        sp = smex_fast_signal(*pp, b, Dl, dl, use_numba=use_numba)
        sm = smex_fast_signal(*pm, b, Dl, dl, use_numba=use_numba)
        J_fd[:, k] = (sp - sm) / (2.0 * eps[k])

    assert np.max(np.abs(J - J_fd)) < 1e-6


def test_smex_batch_and_sandix_integration():
    b = np.array([1.0, 2.5, 5.0, 1.0, 2.5, 5.0])
    Dl = np.array([20.0, 20.0, 20.0, 50.0, 50.0, 50.0])
    acq = AcquisitionParameters(b, Dl, small_delta=16.5)

    params = np.array([[15.0, 2.2, 0.8, 0.45], [40.0, 2.8, 0.9, 0.35], [8.0, 1.8, 0.7, 0.60]])
    S_batch = Smex().get_signal_batch(params, acq)
    for i in range(len(params)):
        assert np.allclose(S_batch[i], Smex().get_signal(params[i], acq), atol=1e-12)

    # SANDIX uses updated scipy_smex transparently
    sdx = Sandix()
    p_sdx = np.array([25.0, 2.4, 0.85, 0.55, 7.0, 0.15])
    s_sdx = sdx.get_signal(p_sdx, acq)
    j_sdx = sdx.get_jacobian(p_sdx, acq)
    assert s_sdx.shape == b.shape and j_sdx.shape == (len(b), 6)
    assert np.all(np.isfinite(s_sdx)) and np.all(np.isfinite(j_sdx))


def test_legacy_backend_and_gem_removal():
    b = np.array([1.0, 3.0, 5.0, 1.0, 3.0, 5.0])
    Dl = np.array([20.0, 20.0, 20.0, 50.0, 50.0, 50.0])
    acq = AcquisitionParameters(b, Dl, small_delta=12.0)
    p = np.array([25.0, 2.2, 0.85, 0.45])

    assert isinstance(find_model("SmexLegacy"), SmexLegacy)
    assert isinstance(find_model("SmexLegacyRiceMean"), SmexRiceMeanLegacy)
    assert isinstance(find_model("SmexRiceMeanLegacy"), SmexRiceMeanLegacy)

    s_fast = Smex(backend="fast").get_signal(p, acq)
    s_leg = Smex(backend="legacy").get_signal(p, acq)
    s_leg_cls = SmexLegacy().get_signal(p, acq)
    assert np.allclose(s_leg, s_leg_cls, atol=1e-15)
    assert np.max(np.abs(s_fast - s_leg)) < 2e-5

    with pytest.raises(ValueError, match="removed"):
        find_model("Gem")
    with pytest.raises(ValueError, match="removed"):
        find_model("GemRiceMean")


@pytest.mark.parametrize("optimizer", ["l-bfgs-b", "trf", "lm"])
def test_nls_optimizers_recover_smex_and_smex_ricemean(optimizer):
    """All three NLS optimizers (l-bfgs-b, trf, lm) must accurately recover SMEX & SmexRiceMean parameters."""
    b = np.array([1.0, 2.5, 5.0, 7.5, 1.0, 2.5, 5.0, 7.5, 1.0, 2.5, 5.0, 7.5])
    Dl = np.array([15.0] * 4 + [30.0] * 4 + [55.0] * 4)
    acq = AcquisitionParameters(b, Dl, small_delta=10.0)

    # 1. Noiseless SMEX
    m = Smex()
    gt = np.array([22.0, 2.3, 0.85, 0.48])
    y = m.get_signal(gt, acq)
    x0 = np.array([35.0, 1.9, 1.1, 0.35])
    sol, _ = nls_loop(y, m, acq, m.param_lim, initial_gt=x0, optimizer=optimizer)
    assert np.allclose(sol, gt, rtol=1e-2, atol=1e-2)

    # 2. Rician-corrected SmexRiceMean (sigma must remain fixed!)
    m_rm = SmexRiceMean()
    gt_rm = np.array([22.0, 2.3, 0.85, 0.48, 0.03])
    y_rm = m_rm.get_signal(gt_rm, acq)
    x0_rm = np.array([35.0, 1.9, 1.1, 0.35, 0.03])
    lim_rm = m_rm.param_lim.copy()
    lim_rm[-1] = [0.03, 0.03]
    sol_rm, _, _ = nls_loop_verified(y_rm, m_rm, acq, lim_rm, initial_gt=x0_rm, max_nls_verif=2, optimizer=optimizer)
    assert np.isclose(sol_rm[-1], 0.03, atol=1e-12)
    assert np.allclose(sol_rm[:4], gt_rm[:4], rtol=2e-2, atol=2e-2)
