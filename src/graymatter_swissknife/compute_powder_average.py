import os
import logging
import argparse
from .powderaverage.powderaverage import powder_average, normalize_sigma, save_data_as_npz


def compute_powder_average(
    dwi_path,
    bvals_path,
    delta_path,
    lowb_noisemap_path,
    out_path,
    mask_path=None,
    small_delta=None,
    b0_threshold=0.01,
    b_tol=0.05,
    debug=False,
):
    """
    Compute the powder average only. This is also done in the estimate_model functions. A mask is optional but highly recommended.

    Parameters
    ----------
    dwi_path : str
        Path to the preprocessed DWI signal.
    bvals_path : str
        Path to the b-values file. b-values must be provided in ms/µm².
    delta_path : str
        Path to the big delta file. Δ must be provided in ms.
    lowb_noisemap_path : str
        Path to the low b-values (b < 2ms/µm²) noise map.
    out_path : str
        Path to the output directory. If the directory does not exist, it will be created.
    mask_path : str, optional
        Path to the mask file. The default is None.
    small_delta : float or str, optional
        Pulse duration δ in ms (single float or path to a `.sdelta` file). Default is None.
    b0_threshold : float, optional
        Volumes with `b <= b0_threshold` (in ms/µm²) are treated as b=0. Default is 0.01.
    b_tol : float, optional
        Shell clustering tolerance in ms/µm² (0.0 for exact equality). Default is 0.05.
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
    _ = save_data_as_npz(
        powder_average_path,
        updated_bvals_path,
        updated_delta_path,
        updated_mask_path,
        out_path,
        normalized_sigma_filename=normalized_sigma_filename,
        small_delta=small_delta,
        debug=debug,
    )


def _parse_small_delta(value):
    try:
        return float(value)
    except ValueError:
        return value


def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description='Compute the powder average only. This is also done in the estimate_model functions. A mask is optional but highly recommended.'
    )
    parser.add_argument('dwi_path', help='path to the preprocessed signals')
    # For conversion from b-values in s/mm² to b-values in ms/µm², divide by 1000
    parser.add_argument('bvals_path', help='path to the b-values (in ms/µm²) txt file')
    parser.add_argument('delta_path', help='path to the diffusion times (in ms) txt file')
    parser.add_argument('lowb_noisemap_path', help='path to the lowb noisemap')
    parser.add_argument('out_path', help='path to the output folder')
    parser.add_argument('--mask_path', help='path to the mask', required=False, default=None)
    parser.add_argument(
        '--small_delta',
        help='small delta (in ms): single float or path to a .sdelta txt file',
        required=False,
        type=_parse_small_delta,
        default=None,
    )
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
    parser.add_argument('--debug', help='debug mode', required=False, action='store_true')
    return parser


def main(argv=None):
    args = _build_arg_parser().parse_args(argv)
    compute_powder_average(
        dwi_path=args.dwi_path,
        bvals_path=args.bvals_path,
        delta_path=args.delta_path,
        lowb_noisemap_path=args.lowb_noisemap_path,
        out_path=args.out_path,
        mask_path=args.mask_path,
        small_delta=args.small_delta,
        b0_threshold=args.b0_threshold,
        b_tol=args.b_tol,
        debug=args.debug,
    )


if __name__ == '__main__':
    main()
