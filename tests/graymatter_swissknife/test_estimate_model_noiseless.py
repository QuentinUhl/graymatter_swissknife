import os
import numpy as np
import nibabel as nib
from src.graymatter_swissknife.estimate_model_noiseless import estimate_model_noiseless


def test_estimate_model_noiseless():
    np.random.seed(123)
    if not os.path.isdir('tests/graymatter_swissknife/data/nexi'):
        os.mkdir('tests/graymatter_swissknife/data/nexi')
    estimate_model_noiseless(
        'Nexi',
        'tests/graymatter_swissknife/data/phantom.nii.gz',
        'tests/graymatter_swissknife/data/phantom.bval',
        'tests/graymatter_swissknife/data/phantom.delta',
        None,
        'tests/graymatter_swissknife/data/nexi',
        mask_path='tests/graymatter_swissknife/data/mask.nii.gz',
        debug=False,
    )

    powder_average_filename = 'tests/graymatter_swissknife/data/nexi/powderaverage_dwi.nii.gz'
    bval_filename = 'tests/graymatter_swissknife/data/nexi/powderaverage.bval'
    delta_filename = 'tests/graymatter_swissknife/data/nexi/powderaverage.delta'
    powder_average_npz_filename = 'tests/graymatter_swissknife/data/nexi/powderaverage_signal.npz'
    updated_mask_filename = 'tests/graymatter_swissknife/data/nexi/updated_mask.nii.gz'

    assert np.allclose(
        nib.load(powder_average_filename).get_fdata(),
        nib.load('tests/graymatter_swissknife/data/powderaverage_dwi_ref.nii.gz').get_fdata(),
        equal_nan=True,
    )
    assert np.allclose(np.loadtxt(bval_filename), np.loadtxt('tests/graymatter_swissknife/data/powderaverage_ref.bval'))
    assert np.allclose(
        np.loadtxt(delta_filename), np.loadtxt('tests/graymatter_swissknife/data/powderaverage_ref.delta')
    )

    os.remove(powder_average_filename)
    os.remove(bval_filename)
    os.remove(delta_filename)
    os.remove(powder_average_npz_filename)
    os.remove(updated_mask_filename)

    parameters = ["t_ex", "di", "de", "f"]
    new_params = []
    ref_params = []
    for param in parameters:
        param_filename = f'tests/graymatter_swissknife/data/nexi/nexi_{param}.nii.gz'
        param_ref_filename = f'tests/graymatter_swissknife/data/models_ref/nexi_{param}_ref.nii.gz'
        new_data = nib.load(param_filename).get_fdata()
        ref_data = nib.load(param_ref_filename).get_fdata()
        assert np.array_equal(np.isnan(new_data), np.isnan(ref_data))
        new_params.append(new_data)
        ref_params.append(ref_data)
        os.remove(param_filename)

    est_sig_filename = 'tests/graymatter_swissknife/data/nexi/nexi_estimated_signal.nii.gz'
    mse_filename = 'tests/graymatter_swissknife/data/nexi/nexi_mse.nii.gz'
    assert os.path.exists(est_sig_filename)
    assert os.path.exists(mse_filename)
    mse_data = nib.load(mse_filename).get_fdata()
    mask = np.isfinite(new_params[0])
    assert np.all(np.isfinite(mse_data[mask]))

    # Verify v2.0.0 optimized grid achieves equal or lower mean MSE than legacy models_ref
    from src.graymatter_swissknife.models.NEXI import Nexi
    from src.graymatter_swissknife.models.parameters.acq_parameters import AcquisitionParameters

    pa_ref = nib.load('tests/graymatter_swissknife/data/powderaverage_dwi_ref.nii.gz').get_fdata()
    acq = AcquisitionParameters(
        np.loadtxt('tests/graymatter_swissknife/data/powderaverage_ref.bval'),
        np.loadtxt('tests/graymatter_swissknife/data/powderaverage_ref.delta'),
    )
    model = Nexi()
    ref_mses = [
        float(np.mean((model.get_signal(np.array([p[idx] for p in ref_params]), acq) - pa_ref[idx]) ** 2))
        for idx in zip(*np.where(mask), strict=True)
    ]
    assert float(np.mean(mse_data[mask])) <= float(np.mean(ref_mses)) + 1e-9

    os.remove(est_sig_filename)
    os.remove(mse_filename)

    os.rmdir('tests/graymatter_swissknife/data/nexi')
