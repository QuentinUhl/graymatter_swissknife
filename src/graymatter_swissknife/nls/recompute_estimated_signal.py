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
    
    :param estimations: Estimated parameters from the NLS.
    :param microstruct_model: Microstructural model to use for signal computation.
    :param acq_param: Acquisition parameters (b-values and deltas).
    :param powder_average_path: Path to the powder average DWI.
    :param updated_mask_path: Path to the updated mask.
    :param out_path: Output path for the estimated signal.
    :param optimization_method: Method used for optimization (e.g., 'NLS').
    :return: Estimated signal as a numpy array.
    """
    
    # Load the powder average DWI
    powder_average_nii = nib.load(powder_average_path)
    powder_average = powder_average_nii.get_fdata()
    
    # Load the updated mask
    updated_mask_nii = nib.load(updated_mask_path)
    updated_mask = updated_mask_nii.get_fdata().astype(bool)
    
    # Get b-values and deltas
    bval = acq_param['bval']
    
    # Get sigma if available
    sigma_nii = nib.load(os.path.join(out_path, 'normalized_sigma.nii.gz'))
    sigma = sigma_nii.get_fdata()
    
    # Flatten the estimations and mask
    parameters_flat = np.array([estimation.flatten() for estimation in estimations])
    parameters_flat_mask = np.array([mask.flatten() for mask in updated_mask])
    
    # Number of voxels
    N = np.prod(updated_mask.shape)
    # Number of masked voxels
    N_masked = np.sum(parameters_flat_mask)

    # Compute the signal using parallelization
    estimated_signal_filename = f'{out_path}/{microstruct_model.name.lower()}_estimated_signal.nii.gz'
    if not os.path.exists(estimated_signal_filename):
        estimated_signal_parallel = Parallel(n_jobs=n_cores)(
            delayed(microstruct_model.get_signal)(parameters_flat[irunning], acq_param) for irunning in tqdm(range(N_masked))
            )
        estimated_signal_parallel = np.array(estimated_signal_parallel)

        # Clip to 0, 1
        estimated_signal_parallel = np.clip(estimated_signal_parallel, 0, 1)
        # Reshape the estimated signal to the original shape
        estimated_signal_parallel_with_nan = np.nan * np.ones((N,) + bval.shape)
        estimated_signal_parallel_with_nan[~parameters_flat_mask, :] = estimated_signal_parallel
        estimated_signal = estimated_signal_parallel_with_nan.reshape(sigma.shape + (-1,))

        # Save the estimated signal
        estimated_signal_nii = nib.Nifti1Image(estimated_signal, sigma_nii.affine)
        nib.save(estimated_signal_nii, estimated_signal_filename)
    else:
        logging.info(f'Magnitude estimated signal already exists: {estimated_signal_filename}')
        logging.info("Clipping to 0, 1")
        # Import the estimated signal
        estimated_signal_nii = nib.load(estimated_signal_filename)
        estimated_signal = estimated_signal_nii.get_fdata()
        estimated_signal = np.clip(estimated_signal, 0, 1)
        # Save the estimated signal
        estimated_signal_nii = nib.Nifti1Image(estimated_signal, sigma_nii.affine)
        nib.save(estimated_signal_nii, estimated_signal_filename)
        logging.info("Clipping done")
    
    # Compute the MSE between the estimated signal and the powder average
    mse_filename = f'{out_path}/{microstruct_model.name.lower()}_mse.nii.gz'
    if not os.path.exists(mse_filename):
        mse = np.mean((powder_average - estimated_signal) ** 2, axis=-1)
        mse_nii = nib.Nifti1Image(mse, powder_average_nii.affine)
        nib.save(mse_nii, mse_filename)
    else:
        logging.info(f'MSE already exists: {mse_filename}')
