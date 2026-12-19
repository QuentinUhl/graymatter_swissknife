import os
import nibabel as nib
import numpy as np
import pytest
from xgboost import XGBRegressor

from graymatter_swissknife.estimate_model import estimate_model
from graymatter_swissknife.estimate_model_noiseless import estimate_model_noiseless
from graymatter_swissknife.estimate_model_preinitialized import estimate_model_preinitialized
from graymatter_swissknife.models.NEXI import NexiRiceMean, Smex, SmexRiceMean
from graymatter_swissknife.models.SANDIX import SandixRiceMean
from graymatter_swissknife.models.parameters.acq_parameters import AcquisitionParameters


def _create_synthetic_nifti_phantom(
    tmp_path,
    model,
    gt_params,
    b_shells=(1.0, 2.5, 5.0, 8.0),
    deltas=(20.0, 45.0),
    small_delta=10.0,
    n_dirs=2,
    sigma_val=0.015,
    s0_val=100.0,
    n_voxels=3,
):
    """Create a compact 3D synthetic NIfTI phantom (2x2x2, n_voxels masked) for fast E2E testing."""
    b_list = []
    delta_list = []
    for d in deltas:
        b_list.append(0.0)
        delta_list.append(d)
        for b in b_shells:
            for _ in range(n_dirs):
                b_list.append(b)
                delta_list.append(d)
    b_all = np.array(b_list, dtype=float)
    delta_all = np.array(delta_list, dtype=float)

    # Unique non-b0 shells matching powder_average output order
    pa_b = np.array([b for _ in deltas for b in b_shells], dtype=float)
    pa_delta = np.array([d for d in deltas for _ in b_shells], dtype=float)
    acq_pa = AcquisitionParameters(pa_b, pa_delta, small_delta=small_delta)

    if model.has_noise_correction:
        full_gt = np.append(np.asarray(gt_params, dtype=float), sigma_val)
    else:
        full_gt = np.asarray(gt_params, dtype=float)
    pa_signal = model.get_signal(full_gt, acq_pa)

    # Expand powder-averaged signal back to full 4D DWI volumes (constant across directions)
    vol_shape = (2, 2, 2)
    mask = np.zeros(vol_shape, dtype=np.uint8)
    coords = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)][:n_voxels]
    for c in coords:
        mask[c] = 1

    dwi = np.zeros(vol_shape + (len(b_all),), dtype=float)
    pa_idx = 0
    for idx, (bv, dv) in enumerate(zip(b_all, delta_all, strict=True)):
        if bv == 0.0:
            val = s0_val
        else:
            # Find matching (bv, dv) in pa_b, pa_delta
            matches = np.where((pa_b == bv) & (pa_delta == dv))[0]
            pa_idx = matches[0]
            val = s0_val * pa_signal[pa_idx]
        for c in coords:
            dwi[c + (idx,)] = val

    noisemap = np.full(vol_shape, sigma_val * s0_val, dtype=float)
    affine = np.eye(4)

    dwi_path = str(tmp_path / "dwi.nii.gz")
    bval_path = str(tmp_path / "dwi.bval")
    delta_path = str(tmp_path / "dwi.delta")
    mask_path = str(tmp_path / "mask.nii.gz")
    noise_path = str(tmp_path / "lowb_noisemap.nii.gz")

    nib.save(nib.Nifti1Image(dwi, affine), dwi_path)
    nib.save(nib.Nifti1Image(mask, affine), mask_path)
    nib.save(nib.Nifti1Image(noisemap, affine), noise_path)
    np.savetxt(bval_path, b_all, fmt="%.3f")
    np.savetxt(delta_path, delta_all, fmt="%.3f")

    return {
        "dwi_path": dwi_path,
        "bval_path": bval_path,
        "delta_path": delta_path,
        "mask_path": mask_path,
        "noise_path": noise_path,
        "mask": mask.astype(bool),
        "small_delta": small_delta,
        "gt_params": np.asarray(gt_params, dtype=float),
        "sigma_val": sigma_val,
        "affine": affine,
    }


@pytest.mark.parametrize("optimizer", ["l-bfgs-b", "trf", "lm"])
def test_e2e_estimate_model_smex_ricemean_optimizers(tmp_path, optimizer):
    """End-to-end estimate_model('Smex') with Rician correction across all 3 NLS optimizers."""
    np.random.seed(42)
    gt = np.array([25.0, 2.5, 0.8, 0.45])
    phantom = _create_synthetic_nifti_phantom(tmp_path, SmexRiceMean(), gt, n_voxels=2)
    out_dir = str(tmp_path / f"out_{optimizer}")

    estimate_model(
        "Smex",
        phantom["dwi_path"],
        phantom["bval_path"],
        phantom["delta_path"],
        phantom["small_delta"],
        phantom["noise_path"],
        out_dir,
        mask_path=phantom["mask_path"],
        nls_optimizer=optimizer,
        compute_error=True,
        n_cores=1,
        debug=False,
    )

    mask = phantom["mask"]
    for idx, pname in enumerate(["t_ex", "di", "de", "f"]):
        fpath = os.path.join(out_dir, f"smex_rice_mean_{pname}.nii.gz")
        assert os.path.exists(fpath)
        data = nib.load(fpath).get_fdata()
        assert data.shape == mask.shape
        np.testing.assert_allclose(data[mask], gt[idx], rtol=5e-2, atol=5e-2)
        assert np.all(np.isnan(data[~mask]))

    est_sig_path = os.path.join(out_dir, "smex_rice_mean_estimated_signal.nii.gz")
    mse_path = os.path.join(out_dir, "smex_rice_mean_mse.nii.gz")
    assert os.path.exists(est_sig_path)
    assert os.path.exists(mse_path)
    mse = nib.load(mse_path).get_fdata()
    assert np.all(mse[mask] < 1e-6)
    assert np.all(np.isnan(mse[~mask]))


def test_e2e_estimate_model_noiseless_smex_fixed_and_adjusted_limits(tmp_path):
    """End-to-end noiseless SMEX with fixed_parameters & adjust_parameter_limits without mutating class defaults."""
    np.random.seed(123)
    gt = np.array([30.0, 2.4, 0.75, 0.50])
    phantom = _create_synthetic_nifti_phantom(tmp_path, Smex(), gt, n_voxels=2)
    out_dir = str(tmp_path / "out_noiseless_smex")
    orig_limits = Smex.classic_limits.copy()

    estimate_model_noiseless(
        "Smex",
        phantom["dwi_path"],
        phantom["bval_path"],
        phantom["delta_path"],
        phantom["small_delta"],
        out_dir,
        mask_path=phantom["mask_path"],
        fixed_parameters=(None, 2.4, None, None),
        adjust_parameter_limits=([5.0, 100.0], None, None, None),
        nls_optimizer="trf",
        compute_error=True,
        n_cores=1,
        debug=False,
    )

    # Class default bounds must remain untouched
    np.testing.assert_allclose(Smex.classic_limits, orig_limits)

    mask = phantom["mask"]
    di_map = nib.load(os.path.join(out_dir, "smex_di.nii.gz")).get_fdata()
    tex_map = nib.load(os.path.join(out_dir, "smex_t_ex.nii.gz")).get_fdata()
    mse_map = nib.load(os.path.join(out_dir, "smex_mse.nii.gz")).get_fdata()

    np.testing.assert_allclose(di_map[mask], 2.4, atol=1e-12)
    np.testing.assert_allclose(tex_map[mask], gt[0], rtol=2e-2, atol=0.5)
    assert np.all(mse_map[mask] < 1e-8)


def test_e2e_estimate_model_preinitialized_full_and_partial(tmp_path):
    """End-to-end estimate_model_preinitialized for both full and partial preinitialization."""
    np.random.seed(99)
    gt = np.array([25.0, 2.5, 0.8, 0.45])
    phantom = _create_synthetic_nifti_phantom(tmp_path, SmexRiceMean(), gt, n_voxels=2)

    # Create preinitialization NIfTI maps slightly perturbed from ground truth
    preinit_dir = tmp_path / "preinit_maps"
    preinit_dir.mkdir()
    preinit_paths = {}
    perturbed = [22.0, 2.3, 0.9, 0.42]
    for pname, val in zip(["t_ex", "Di", "De", "f"], perturbed, strict=True):
        arr = np.full(phantom["mask"].shape, val, dtype=float)
        p = str(preinit_dir / f"init_{pname}.nii.gz")
        nib.save(nib.Nifti1Image(arr, phantom["affine"]), p)
        preinit_paths[pname] = p

    # Full preinitialization (all 4 non-sigma parameters)
    out_full = str(tmp_path / "out_preinit_full")
    estimate_model_preinitialized(
        "Smex",
        phantom["dwi_path"],
        phantom["bval_path"],
        phantom["delta_path"],
        phantom["small_delta"],
        phantom["noise_path"],
        out_full,
        preinit_params=preinit_paths,
        mask_path=phantom["mask_path"],
        nls_optimizer="trf",
        n_cores=1,
    )
    mask = phantom["mask"]
    for idx, pname in enumerate(["t_ex", "di", "de", "f"]):
        data = nib.load(os.path.join(out_full, f"smex_rice_mean_{pname}.nii.gz")).get_fdata()
        np.testing.assert_allclose(data[mask], gt[idx], rtol=5e-2, atol=5e-2)

    # Partial preinitialization (only 2 parameters provided)
    out_partial = str(tmp_path / "out_preinit_partial")
    estimate_model_preinitialized(
        "Smex",
        phantom["dwi_path"],
        phantom["bval_path"],
        phantom["delta_path"],
        phantom["small_delta"],
        phantom["noise_path"],
        out_partial,
        preinit_params={"t_ex": preinit_paths["t_ex"], "f": preinit_paths["f"]},
        mask_path=phantom["mask_path"],
        nls_optimizer="l-bfgs-b",
        n_cores=1,
    )
    for pname in ["t_ex", "di", "de", "f"]:
        data = nib.load(os.path.join(out_partial, f"smex_rice_mean_{pname}.nii.gz")).get_fdata()
        assert np.all(np.isfinite(data[mask]))


def test_e2e_smex_legacy_and_sandix_ricemean(tmp_path):
    """End-to-end verification of SmexLegacy (noiseless) and SandixRiceMean (with fixed soma)."""
    np.random.seed(7)
    gt_smex = np.array([25.0, 2.5, 0.8, 0.45])
    (tmp_path / "smex_leg").mkdir()
    # Moderate b-values so legacy's truncated Lie-series Jacobian stays well-behaved
    phantom_smex = _create_synthetic_nifti_phantom(
        tmp_path / "smex_leg",
        Smex(),
        gt_smex,
        b_shells=(0.5, 1.5, 2.5, 3.5),
        deltas=(20.0, 35.0),
        n_voxels=1,
    )
    out_leg = str(tmp_path / "out_smex_legacy")

    estimate_model_noiseless(
        "SmexLegacy",
        phantom_smex["dwi_path"],
        phantom_smex["bval_path"],
        phantom_smex["delta_path"],
        phantom_smex["small_delta"],
        out_leg,
        mask_path=phantom_smex["mask_path"],
        fixed_parameters=(None, 2.5, 0.8, None),  # Keeps legacy grid search fast
        compute_error=True,
        n_cores=1,
    )
    mask_leg = phantom_smex["mask"]
    for pname in ["t_ex", "di", "de", "f", "mse"]:
        fpath = os.path.join(out_leg, f"smex_legacy_{pname}.nii.gz")
        assert os.path.exists(fpath)
        assert np.all(np.isfinite(nib.load(fpath).get_fdata()[mask_leg]))
    tex_leg = nib.load(os.path.join(out_leg, "smex_legacy_t_ex.nii.gz")).get_fdata()
    f_leg = nib.load(os.path.join(out_leg, "smex_legacy_f.nii.gz")).get_fdata()
    np.testing.assert_allclose(tex_leg[mask_leg], gt_smex[0], rtol=1e-1, atol=1.0)
    np.testing.assert_allclose(f_leg[mask_leg], gt_smex[3], rtol=5e-2, atol=0.02)

    # SandixRiceMean end-to-end (with fixed Di, rs, fs so grid search is instant)
    gt_sandix = np.array([25.0, 2.5, 0.8, 0.55, 7.0, 0.2])
    (tmp_path / "sandix").mkdir()
    phantom_sandix = _create_synthetic_nifti_phantom(tmp_path / "sandix", SandixRiceMean(), gt_sandix, n_voxels=1)
    out_sandix = str(tmp_path / "out_sandix")

    estimate_model(
        "Sandix",
        phantom_sandix["dwi_path"],
        phantom_sandix["bval_path"],
        phantom_sandix["delta_path"],
        phantom_sandix["small_delta"],
        phantom_sandix["noise_path"],
        out_sandix,
        mask_path=phantom_sandix["mask_path"],
        fixed_parameters=(None, 2.5, None, None, 7.0, 0.2),
        nls_optimizer="trf",
        compute_error=True,
        n_cores=1,
    )
    mask_sx = phantom_sandix["mask"]
    mse_sx = nib.load(os.path.join(out_sandix, "sandix_rice_mean_mse.nii.gz")).get_fdata()
    tex_sx = nib.load(os.path.join(out_sandix, "sandix_rice_mean_t_ex.nii.gz")).get_fdata()
    assert np.all(mse_sx[mask_sx] < 1e-5)
    np.testing.assert_allclose(tex_sx[mask_sx], gt_sandix[0], rtol=1e-1, atol=1.0)


def test_e2e_estimate_model_xgboost_with_compute_error(tmp_path):
    """End-to-end estimate_model(..., optimization_method='XGBoost', compute_error=True) on a Rician model."""
    np.random.seed(11)
    gt = np.array([25.0, 2.5, 0.8, 0.45])
    phantom = _create_synthetic_nifti_phantom(tmp_path, NexiRiceMean(), gt, small_delta=None, n_voxels=2)

    # Train a tiny fast CPU XGBRegressor with matching input/output shapes (8 shells -> 4 normalized params)
    X_train = np.random.uniform(0.05, 0.95, size=(64, 8))
    y_train = np.random.uniform(0.2, 0.8, size=(64, 4))
    reg = XGBRegressor(n_estimators=5, max_depth=3, tree_method="hist", device="cpu", n_jobs=1)
    reg.fit(X_train, y_train)
    xgb_path = str(tmp_path / "tiny_nexi_xgb.json")
    reg.save_model(xgb_path)

    out_xgb = str(tmp_path / "out_xgb")
    estimate_model(
        "Nexi",
        phantom["dwi_path"],
        phantom["bval_path"],
        phantom["delta_path"],
        None,
        phantom["noise_path"],
        out_xgb,
        mask_path=phantom["mask_path"],
        optimization_method="XGBoost",
        xgboost_model_path=xgb_path,
        retrain_xgboost=False,
        compute_error=True,
        force_cpu=True,
        n_cores=1,
    )

    mask = phantom["mask"]
    for pname in ["t_ex", "di", "de", "f"]:
        fpath = os.path.join(out_xgb, f"xgboost_nexi_rice_mean_{pname}.nii.gz")
        assert os.path.exists(fpath)
        assert np.all(np.isfinite(nib.load(fpath).get_fdata()[mask]))

    assert os.path.exists(os.path.join(out_xgb, "nexi_rice_mean_estimated_signal.nii.gz"))
    mse = nib.load(os.path.join(out_xgb, "nexi_rice_mean_mse.nii.gz")).get_fdata()
    assert np.all(np.isfinite(mse[mask]))


def test_e2e_multi_small_delta_smex_ricemean(tmp_path):
    """End-to-end multi-delta protocol passing a .sdelta file to estimate_model('Smex')."""
    np.random.seed(2026)
    gt = np.array([25.0, 2.5, 0.8, 0.45])
    sigma_val = 0.015
    s0_val = 100.0
    b_shells = (1.0, 2.5, 5.0, 8.0)
    timings = [(20.0, 6.0), (45.0, 14.0)]  # Two distinct (Delta, small_delta) pairs

    b_list, delta_list, sdelta_list = [], [], []
    for d_big, d_small in timings:
        b_list.append(0.0)
        delta_list.append(d_big)
        sdelta_list.append(d_small)
        for bv in b_shells:
            for _ in range(2):
                b_list.append(bv)
                delta_list.append(d_big)
                sdelta_list.append(d_small)

    b_all = np.array(b_list, dtype=float)
    delta_all = np.array(delta_list, dtype=float)
    sdelta_all = np.array(sdelta_list, dtype=float)

    pa_b = np.array([bv for _ in timings for bv in b_shells], dtype=float)
    pa_delta = np.array([d_big for d_big, _ in timings for _ in b_shells], dtype=float)
    pa_sdelta = np.array([d_small for _, d_small in timings for _ in b_shells], dtype=float)
    acq_pa = AcquisitionParameters(pa_b, pa_delta, small_delta=pa_sdelta)
    pa_sig = SmexRiceMean().get_signal(np.append(gt, sigma_val), acq_pa)

    vol_shape = (2, 2, 2)
    mask = np.zeros(vol_shape, dtype=np.uint8)
    coords = [(0, 0, 0), (0, 0, 1)]
    for c in coords:
        mask[c] = 1

    dwi = np.zeros(vol_shape + (len(b_all),), dtype=float)
    for idx, (bv, dv, sdv) in enumerate(zip(b_all, delta_all, sdelta_all, strict=True)):
        if bv == 0.0:
            val = s0_val
        else:
            m = np.where((pa_b == bv) & (pa_delta == dv) & (pa_sdelta == sdv))[0][0]
            val = s0_val * pa_sig[m]
        for c in coords:
            dwi[c + (idx,)] = val

    affine = np.eye(4)
    dwi_path = str(tmp_path / "dwi.nii.gz")
    bval_path = str(tmp_path / "dwi.bval")
    delta_path = str(tmp_path / "dwi.delta")
    sdelta_path = str(tmp_path / "dwi.sdelta")
    mask_path = str(tmp_path / "mask.nii.gz")
    noise_path = str(tmp_path / "lowb_noisemap.nii.gz")

    nib.save(nib.Nifti1Image(dwi, affine), dwi_path)
    nib.save(nib.Nifti1Image(mask, affine), mask_path)
    nib.save(nib.Nifti1Image(np.full(vol_shape, sigma_val * s0_val), affine), noise_path)
    np.savetxt(bval_path, b_all, fmt="%.3f")
    np.savetxt(delta_path, delta_all, fmt="%.3f")
    np.savetxt(sdelta_path, sdelta_all, fmt="%.3f")

    out_dir = str(tmp_path / "out_multi_sdelta")
    estimate_model(
        "Smex",
        dwi_path,
        bval_path,
        delta_path,
        sdelta_path,
        noise_path,
        out_dir,
        mask_path=mask_path,
        nls_optimizer="trf",
        compute_error=True,
        n_cores=1,
    )

    assert os.path.exists(os.path.join(out_dir, "powderaverage.sdelta"))
    np.testing.assert_allclose(np.loadtxt(os.path.join(out_dir, "powderaverage.sdelta")), pa_sdelta)
    mask_b = mask.astype(bool)
    for idx, pname in enumerate(["t_ex", "di", "de", "f"]):
        data = nib.load(os.path.join(out_dir, f"smex_rice_mean_{pname}.nii.gz")).get_fdata()
        np.testing.assert_allclose(data[mask_b], gt[idx], rtol=5e-2, atol=5e-2)
    mse = nib.load(os.path.join(out_dir, "smex_rice_mean_mse.nii.gz")).get_fdata()
    assert np.all(mse[mask_b] < 1e-6)
