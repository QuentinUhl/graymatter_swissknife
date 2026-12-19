#%%


import os
import sys
import logging
import numpy as np
import nibabel as nib

# Delay and parallel
from tqdm import tqdm
from joblib import Parallel, delayed


def recompute_estimated_signal(estimations, microstruct_model, acq_param, powder_average_path, updated_mask_path, out_path, n_cores):
    """
    Recompute the estimated signal using the estimations and the microstructural model.

    :param estimations: Estimated parameters from the NLS, shape (N_masked, n_params).
    :param microstruct_model: Microstructural model to use for signal computation.
    :param acq_param: AcquisitionParameters instance.
    :param powder_average_path: Path to the powder average DWI.
    :param updated_mask_path: Path to the updated mask.
    :param out_path: Output path for the estimated signal.
    :param n_cores: Number of cores for joblib parallelization.
    :return: Estimated signal as a numpy array.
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
            f"Number of estimated voxels ({estimations.shape[0]}) does not match "
            f"number of masked voxels ({n_masked})."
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
