import os
import logging
import argparse
import numpy as np
from .powderaverage.powderaverage import (
    normalize_sigma,
    powder_average,
    resolve_acq_small_delta,
    save_data_as_npz,
)
from .models.find_model import find_model
from .models.parameters.acq_parameters import AcquisitionParameters
from .models.parameters.save_parameters import save_estimations_as_nifti, save_initialization_as_nifti
from .nls.nls import nls_parallel
from .nls.gridsearch import find_nls_initialization


def estimate_model(
    model_name,
    dwi_path,
    bvals_path,
    delta_path,
    small_delta,
    lowb_noisemap_path,
    out_path,
    mask_path=None,
    fixed_parameters=None,
    adjust_parameter_limits=None,
    save_nls_initialization=False,
    optimization_method='NLS',
    nls_optimizer='l-bfgs-b',
    xgboost_model_path=None,
    retrain_xgboost=False,
    n_cores=-1,
    compute_error=True,
    force_cpu=False,
    b0_threshold=0.01,
    b_tol=0.05,
    seed=None,
    debug=False,
):
    """
    Estimate the model parameters for a given set of preprocessed signals,
    providing the b-values, diffusion times and low b-values noise map. A mask is optional but highly recommended.

    Parameters
    ----------
    dwi_path : str
        Path to the preprocessed DWI signal.
    bvals_path : str
        Path to the b-values file. b-values must be provided in ms/µm².
    delta_path : str
        Path to the big delta file. Δ must be provided in ms.
    small_delta : float
        Small delta value in ms.
    lowb_noisemap_path : str
        Path to the low b-values (b < 2ms/µm²) noise map.
    out_path : str
        Path to the output directory. If the directory does not exist, it will be created.
    mask_path : str, optional
        Path to the mask file. The default is None.
    fixed_parameters : tuple, optional
        Allows to fix some parameters of the model if not set to None. Tuple of fixed parameters for the model.
        The tuple must have the same length as the number of parameters of the model (with or without noise correction).
        Example of use: Fix Di to 2.0µm²/ms and De to 1.0µm²/ms in the NEXI model by specifying fixed_parameters=(None, 2.0 , 1.0, None)
    adjust_parameter_limits : tuple, optional
        Allows to adjust the parameter limits for the Non-Linear Least Squares if not set to None. Tuple of adjusted parameter limits for the model.
        The tuple must have the same length as the number of parameters of the model (with or without noise correction).
        Example of use: Adjust the parameter limits for Di to [1.5, 2.5]µm²/ms and De to [0.5, 1.5]µm²/ms in the NEXI model by specifying adjust_parameter_limits=(None, [1.5, 2.5], [0.5, 1.5], None)
    optimization_method : string, optional
        Optimization method to use. 'NLS' for Non-Linear Least Squares. 'XGBoost' for XGBoost (Machine Learning).
        The default is 'NLS'.
    xgboost_model_path : string, optional
        Path to your future or pretrained XGBoost model file. Allowed file extensions are json or ubj.
        Example: 'yourfolder/cohort_microstructuremodel.ubj'.
        The default is None.
    retrain_xgboost : bool, optional
        If True, the XGBoost model will be retrained. If False, the XGBoost model will be loaded from the xgboost_model_path.
    n_cores : int, optional
        Number of cores to use for the parallelization. If -1, all available cores are used. The default is -1.
    debug : bool, optional
        Debug mode. The default is False.

    Returns
    -------
    None.
    """
    # Configure logging
    logging.basicConfig(level=logging.INFO, format='%(message)s')  # Set the logging level to INFO or desired level

    # Create the output directory if it does not exist
    if not os.path.exists(out_path):
        os.makedirs(out_path)

    # Convert into powder average
    powder_average_path, updated_bvals_path, updated_delta_path, updated_mask_path = powder_average(
        dwi_path,
        bvals_path,
        delta_path,
        mask_path,
        out_path,
        small_delta=small_delta,
        b0_threshold=b0_threshold,
        b_tol=b_tol,
        debug=debug,
    )
    # NEXI with Rician Mean correction
    normalized_sigma_filename = normalize_sigma(
        dwi_path, lowb_noisemap_path, bvals_path, out_path, b0_threshold=b0_threshold
    )
    powder_average_signal_npz_filename = save_data_as_npz(
        powder_average_path,
        updated_bvals_path,
        updated_delta_path,
        updated_mask_path,
        out_path,
        normalized_sigma_filename=normalized_sigma_filename,
        small_delta=small_delta,
        debug=debug,
    )

    # Load the powder average signal, normalized sigma, b-values and diffusion time (acquisition parameters)
    powder_average_signal_npz = np.load(powder_average_signal_npz_filename)
    signal = powder_average_signal_npz['signal']
    voxel_nb = len(signal)
    sigma = powder_average_signal_npz['sigma']
    bvals = powder_average_signal_npz['b']
    delta = powder_average_signal_npz['delta']
    acq_small_delta = resolve_acq_small_delta(small_delta, out_path)
    acq_param = AcquisitionParameters(bvals, delta, small_delta=acq_small_delta)

    # Estimate the model parameters

    # Define the parameter limits for the Non-Linear Least Squares
    microstruct_model = find_model(model_name + 'RiceMean')
    parameter_limits = microstruct_model.param_lim
    grid_search_nb_points = microstruct_model.grid_search_nb_points
    max_nls_verif = 1

    # Replace the NLS parameter limits if adjust_parameter_limits is provided
    if adjust_parameter_limits is not None:
        # Assert that the number of parameters in the model and the number of fixed parameters are the same
        assert (len(adjust_parameter_limits) == microstruct_model.n_params - 1) or (
            len(adjust_parameter_limits) == microstruct_model.n_params
        ), (
            "The number of parameters in the model and the length of adjust_parameter_limits are different. Set the unchanged parameter limits in the adjust_parameter_limits tuple to None."
        )
        if microstruct_model.has_noise_correction and len(adjust_parameter_limits) == microstruct_model.n_params - 1:
            adjust_parameter_limits = list(adjust_parameter_limits) + [microstruct_model.classic_limits[-1]]

        # Replace the NLS parameter limits for the adjusted parameters
        for i, adj_lim in enumerate(adjust_parameter_limits):
            if adj_lim is not None:
                assert len(adj_lim) == 2, "The adjusted parameter limits must be a tuple of two values."
                parameter_limits[i] = [adj_lim[0], adj_lim[1]]

    # Replace the NLS parameter limits for the fixed parameters if provided
    if fixed_parameters is not None:
        # Assert that the number of parameters in the model and the number of fixed parameters are the same
        assert (len(fixed_parameters) == microstruct_model.n_params - 1) or (
            len(fixed_parameters) == microstruct_model.n_params
        ), (
            "The number of parameters in the model and the length of fixed_parameters are different. Set the moving parameters in the fixed_parameters tuple to None."
        )

        # Replace the NLS parameter limits for the fixed parameters
        for i, fixed_param in enumerate(fixed_parameters):
            if fixed_param is not None:
                parameter_limits[i] = [fixed_param, fixed_param]

    # Update the parameter limits in the microstructure model
    microstruct_model.param_lim = parameter_limits

    # Check the optimization method
    optimization_method = optimization_method.lower()
    assert optimization_method in ['nls', 'xgboost', 'xgboost_powered_nls'], (
        "The optimization method must be 'NLS' or 'XGBoost'."
    )

    ##########################################################################
    # NLS
    ##########################################################################

    if optimization_method == 'nls':
        # Compute the initial Ground Truth to start the NLS with if requested
        initial_grid_search = True
        initial_gt = None
        if initial_grid_search:
            initial_gt = find_nls_initialization(
                signal,
                sigma,
                voxel_nb,
                acq_param,
                microstruct_model,
                parameter_limits,
                grid_search_nb_points,
                debug=debug,
                seed=seed,
            )
            # Print how many problems were found in the initialization
            if debug:
                problematic_init_mask = np.any(np.isinf(initial_gt), axis=1) | np.any(np.isnan(initial_gt), axis=1)
                number_of_problems = np.sum(problematic_init_mask)
                if number_of_problems > 0:
                    logging.info(
                        f"Problems found in the initialization: {np.sum(np.isnan(initial_gt))} out of {voxel_nb} voxels."
                    )
                    logging.info(f"Some of the problems are: {initial_gt[problematic_init_mask]}")

            # Save the initialization as nifti
            if save_nls_initialization:
                save_initialization_as_nifti(
                    initial_gt, microstruct_model, powder_average_path, updated_mask_path, out_path
                )

        # Compute the NLS estimations
        nls_seed = int(np.random.default_rng(seed).integers(0, 2**31 - 1)) if seed is not None else None
        estimations, estimation_init = nls_parallel(
            signal,
            voxel_nb,
            microstruct_model,
            acq_param,
            nls_param_lim=parameter_limits,
            max_nls_verif=max_nls_verif,
            initial_gt=initial_gt,
            n_cores=n_cores,
            optimizer=nls_optimizer,
            seed=nls_seed,
        )

    ##########################################################################
    # XGBoost
    ##########################################################################

    elif optimization_method == 'xgboost':
        # Import the XGBoost functions
        try:
            from .xgboost.define_xgboost_model import define_xgboost_model
            from .xgboost.apply_xgboost_model import apply_xgboost_model
        except ImportError as exc:
            raise ImportError(
                'XGBoost optimization requires the optional ML dependencies. '
                'Install them with: pip install "graymatter_swissknife[ml]"'
            ) from exc

        # No initialization in XGBoost
        estimation_init = None

        # Check if the XGBoost model path is provided
        assert xgboost_model_path is not None, (
            "The XGBoost model path must be provided, either to save or load the model."
        )

        # Define the XGBoost model from a file or generate and train it
        n_training_samples = 1000000
        xgboost_model = define_xgboost_model(
            xgboost_model_path,
            retrain_xgboost,
            microstruct_model,
            acq_param,
            n_training_samples,
            sigma,
            force_cpu,
            n_cores,
        )

        # Apply the XGBoost model
        estimations = apply_xgboost_model(xgboost_model, signal, microstruct_model)

    ##########################################################################
    # XGBoost_powered_NLS
    ##########################################################################

    elif optimization_method == 'xgboost_powered_nls':
        # Import the XGBoost functions
        try:
            from .xgboost.define_xgboost_forward_model import define_xgboost_forward_model
            from .xgboost.xgboost_powered_nls import xgboost_powered_nls_parallel
            from .xgboost.xgboost_powered_gridsearch import find_nls_initialization_with_xgboost
        except ImportError as exc:
            raise ImportError(
                'XGBoost-powered NLS requires the optional ML dependencies. '
                'Install them with: pip install "graymatter_swissknife[ml]"'
            ) from exc

        # No initialization in XGBoost
        estimation_init = None

        # Check if the XGBoost model path is provided
        assert xgboost_model_path is not None, (
            "The XGBoost model path must be provided, either to save or load the model."
        )

        # Define the XGBoost model from a file or generate and train it
        n_training_samples = 1000000
        if microstruct_model.has_noise_correction:
            xgb_forward_model = microstruct_model.non_corrected_model
        else:
            xgb_forward_model = microstruct_model
        xgboost_model = define_xgboost_forward_model(
            xgboost_model_path, retrain_xgboost, xgb_forward_model, acq_param, n_training_samples, force_cpu, n_cores
        )

        # Compute the initial Ground Truth to start the NLS with if requested
        initial_gt = find_nls_initialization_with_xgboost(
            xgboost_model, signal, sigma, voxel_nb, acq_param, microstruct_model, grid_search_nb_points, debug=debug
        )
        # Print how many problems were found in the initialization
        if debug:
            problematic_init_mask = np.any(np.isinf(initial_gt), axis=1) | np.any(np.isnan(initial_gt), axis=1)
            number_of_problems = np.sum(problematic_init_mask)
            if number_of_problems > 0:
                logging.info(
                    f"Problems found in the initialization: {np.sum(np.isnan(initial_gt))} out of {voxel_nb} voxels."
                )
                logging.info(f"Some of the problems are: {initial_gt[problematic_init_mask]}")

        # Save the initialization as nifti
        if save_nls_initialization:
            save_initialization_as_nifti(
                initial_gt, microstruct_model, powder_average_path, updated_mask_path, out_path
            )

        # Compute the NLS estimations
        estimations, estimation_init = xgboost_powered_nls_parallel(
            xgboost_model,
            signal,
            voxel_nb,
            microstruct_model,
            nls_param_lim=parameter_limits,
            max_nls_verif=max_nls_verif,
            initial_gt=initial_gt,
        )

    else:
        raise ValueError("The optimization method must be 'NLS' or 'XGBoost'.")

    # Save the model parameters
    if debug:
        np.savez_compressed(
            f'{out_path}/{microstruct_model.name.lower()}_estimations.npz',
            estimations=estimations,
            estimation_init=estimation_init,
        )

    # Save the model parameters as nifti
    save_estimations_as_nifti(
        estimations, microstruct_model, powder_average_path, updated_mask_path, out_path, optimization_method
    )

    # Compute the error if requested
    if compute_error:
        from .nls.recompute_estimated_signal import recompute_estimated_signal

        # XGBoost returns only non-noise parameters; append normalized sigma for Rician signal recomputation
        estimations_for_signal = estimations
        if microstruct_model.has_noise_correction and estimations.shape[1] == microstruct_model.n_params - 1:
            estimations_for_signal = np.hstack((estimations, sigma[:, None]))
        # Recompute the estimated signal
        recompute_estimated_signal(
            estimations_for_signal,
            microstruct_model,
            acq_param,
            powder_average_path,
            updated_mask_path,
            out_path,
            n_cores,
        )


def _str2bool(value):
    if isinstance(value, bool):
        return value
    val = str(value).strip().lower()
    if val in ('yes', 'true', 't', 'y', '1'):
        return True
    if val in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{value}'.")


def _parse_small_delta(value):
    try:
        return float(value)
    except ValueError:
        return value


def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description='Estimate the NEXI model parameters for a given set of preprocessed '
        'signals, providing the b-values and diffusion time.'
    )
    parser.add_argument(
        'model_name',
        help='microstructure model name between Nexi, Smex, SmexLegacy, Sandi, and Sandix. NexiDot is also possible.',
    )
    parser.add_argument('dwi_path', help='path to the preprocessed signals')
    # For conversion from b-values in s/µm² to b-values in ms/µm², divide by 1000
    parser.add_argument('bvals_path', help='path to the b-values (in ms/µm²) txt file')
    parser.add_argument('delta_path', help='path to the diffusion times (in ms) txt file')
    parser.add_argument('lowb_noisemap_path', help='path to the lowb noisemap')
    parser.add_argument('out_path', help='path to the output folder')
    # potential arguments
    # Set to None if not provided
    parser.add_argument(
        '--small_delta',
        help='small delta (in ms): single float or path to a .sdelta txt file',
        required=False,
        type=_parse_small_delta,
        default=None,
    )
    parser.add_argument('--mask_path', help='path to the mask', required=False, default=None)
    parser.add_argument('--fixed_parameters', help='tuple of fixed parameters', required=False, default=None)
    parser.add_argument(
        '--adjust_parameter_limits', help='tuple of adjusted parameter limits', required=False, default=None
    )
    parser.add_argument(
        '--save_nls_initialization',
        help='boolean to save the Non-Linear Least Square initialization',
        required=False,
        type=_str2bool,
        default=False,
    )
    parser.add_argument('--optimization_method', help='optimization method to use', required=False, default='NLS')
    parser.add_argument(
        '--nls_optimizer', help="NLS optimizer backend ('l-bfgs-b', 'trf', or 'lm')", required=False, default='l-bfgs-b'
    )
    parser.add_argument('--xgboost_model_path', help='path to the XGBoost model file', required=False, default=None)
    parser.add_argument('--retrain_xgboost', help='retrain the XGBoost model', required=False, action='store_true')
    parser.add_argument(
        '--n_cores', help='number of cores to use for the parallelization', required=False, type=int, default=-1
    )
    parser.add_argument(
        '--compute_error', help='boolean to turn on/off error computation', required=False, type=_str2bool, default=True
    )
    parser.add_argument('--force_cpu', help='debug mode - GPU low memory', required=False, action='store_true')
    parser.add_argument(
        '--b0_threshold',
        help='maximum b-value (ms/µm²) treated as b=0 (default: 0.01; 0.0 for exact b=0)',
        required=False,
        type=float,
        default=0.01,
    )
    parser.add_argument(
        '--b_tol',
        help='shell grouping tolerance in ms/µm² (default: 0.05; 0 for exact equality)',
        required=False,
        type=float,
        default=0.05,
    )
    parser.add_argument(
        '--seed',
        help='random seed for reproducible grid jitter and NLS restarts',
        required=False,
        type=int,
        default=None,
    )
    parser.add_argument('--debug', help='debug mode', required=False, action='store_true')
    return parser


def main(argv=None):
    args = _build_arg_parser().parse_args(argv)
    estimate_model(
        model_name=args.model_name,
        dwi_path=args.dwi_path,
        bvals_path=args.bvals_path,
        delta_path=args.delta_path,
        small_delta=args.small_delta,
        lowb_noisemap_path=args.lowb_noisemap_path,
        out_path=args.out_path,
        mask_path=args.mask_path,
        fixed_parameters=args.fixed_parameters,
        adjust_parameter_limits=args.adjust_parameter_limits,
        save_nls_initialization=args.save_nls_initialization,
        optimization_method=args.optimization_method,
        nls_optimizer=args.nls_optimizer,
        xgboost_model_path=args.xgboost_model_path,
        retrain_xgboost=args.retrain_xgboost,
        n_cores=args.n_cores,
        compute_error=args.compute_error,
        force_cpu=args.force_cpu,
        b0_threshold=args.b0_threshold,
        b_tol=args.b_tol,
        seed=args.seed,
        debug=args.debug,
    )


if __name__ == '__main__':
    main()
