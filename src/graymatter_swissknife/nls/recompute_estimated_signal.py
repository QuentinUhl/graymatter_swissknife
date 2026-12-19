# SPDX-FileCopyrightText: 2023-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

# %%


import os
import logging
import numpy as np
import nibabel as nib

# Delay and parallel
from tqdm import tqdm
from joblib import Parallel, delayed


def recompute_estimated_signal(
    estimations, microstruct_model, acq_param, powder_average_path, updated_mask_path, out_path, n_cores
):
    """Recompute the predicted powder-averaged signal and voxelwise MSE from fitted parameters.

    Saves `<model>_estimated_signal.nii.gz` and `<model>_mse.nii.gz` in `out_path`.

    Parameters
    ----------
    estimations : ndarray, shape (N_masked, n_params)
        Estimated parameters from NLS or XGBoost (including `sigma` for Rician models).
    microstruct_model : MicroStructModel
        Microstructure model used to evaluate the forward signal.
    acq_param : AcquisitionParameters
        Acquisition parameters (`b`, `delta`, `small_delta`).
    powder_average_path : str
        Path to `powderaverage_dwi.nii.gz`.
    updated_mask_path : str or None
        Path to `updated_mask.nii.gz`.
    out_path : str
        Output directory where predicted signal and MSE NIfTI files are written.
    n_cores : int
        Number of CPU cores for `joblib` parallelization (`-1` uses all cores).

    Returns
    -------
    estimated_signal : ndarray
        4D array of recomputed powder-averaged signals (`NaN` outside the mask).
    """

    # Load the powder average DWI
    powder_average_nii = nib.load(powder_average_path)
    powder_average = powder_average_nii.get_fdata()
    aff, hdr = powder_average_nii.affine, powder_average_nii.header

    # Load the updated mask (matching save_data_as_npz / save_estimations_as_nifti)
    valid_pa = ~np.any(np.isnan(powder_average), axis=-1) if powder_average.ndim == 4 else ~np.isnan(powder_average)
    if updated_mask_path is not None:
        updated_mask = (nib.load(updated_mask_path).get_fdata() > 0).astype(bool) & valid_pa
    else:
        updated_mask = valid_pa

    estimations = np.asarray(estimations, dtype=float)
    n_masked = int(np.sum(updated_mask))
    if estimations.shape[0] != n_masked:
        raise ValueError(
            f"Number of estimated voxels ({estimations.shape[0]}) does not match number of masked voxels ({n_masked})."
        )

    # Compute the signal using parallelization
    estimated_signal_filename = f'{out_path}/{microstruct_model.name.lower()}_estimated_signal.nii.gz'
    if not os.path.exists(estimated_signal_filename):
        estimated_signal_parallel = Parallel(n_jobs=n_cores)(
            delayed(microstruct_model.get_signal)(estimations[irunning], acq_param)
            for irunning in tqdm(range(n_masked))
        )
        estimated_signal_parallel = np.clip(np.asarray(estimated_signal_parallel, dtype=float), 0, 1)

        # Reshape the estimated signal to the original 4D shape
        estimated_signal = np.full(updated_mask.shape + (acq_param.nb_acq,), np.nan, dtype=float)
        estimated_signal[updated_mask] = estimated_signal_parallel

        # Save the estimated signal
        estimated_signal_nii = nib.Nifti1Image(estimated_signal, aff, hdr)
        nib.save(estimated_signal_nii, estimated_signal_filename)
    else:
        logging.info(f'Magnitude estimated signal already exists: {estimated_signal_filename}')
        logging.info("Clipping to 0, 1")
        estimated_signal_nii = nib.load(estimated_signal_filename)
        estimated_signal = np.clip(estimated_signal_nii.get_fdata(), 0, 1)
        estimated_signal_nii = nib.Nifti1Image(estimated_signal, aff, hdr)
        nib.save(estimated_signal_nii, estimated_signal_filename)
        logging.info("Clipping done")

    # Compute the MSE between the estimated signal and the powder average
    mse_filename = f'{out_path}/{microstruct_model.name.lower()}_mse.nii.gz'
    if not os.path.exists(mse_filename):
        mse = np.mean((powder_average - estimated_signal) ** 2, axis=-1)
        mse_nii = nib.Nifti1Image(mse, aff, hdr)
        nib.save(mse_nii, mse_filename)
    else:
        logging.info(f'MSE already exists: {mse_filename}')

    return estimated_signal
