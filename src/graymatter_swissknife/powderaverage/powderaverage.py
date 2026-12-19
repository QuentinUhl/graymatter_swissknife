# SPDX-FileCopyrightText: 2023-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import os
import logging
import warnings
import numpy as np
import nibabel as nib


def _load_per_volume_small_delta(small_delta):
    """Return a 1D float array if `small_delta` is a file path or array-like, else None."""
    if small_delta is None:
        return None
    if isinstance(small_delta, (str, os.PathLike)):
        if os.path.isfile(small_delta):
            arr = np.atleast_1d(np.loadtxt(small_delta).astype(float))
            return arr if arr.size > 1 else None
        return None
    if np.isscalar(small_delta) or np.ndim(small_delta) == 0:
        return None
    return np.asarray(small_delta, dtype=float).ravel()


def resolve_acq_small_delta(small_delta, out_path):
    """Resolve `small_delta` for `AcquisitionParameters` (scalar float, None, or powder-averaged 1D array)."""
    if small_delta is None:
        return None
    pa_sdelta_path = f'{out_path}/powderaverage.sdelta'
    if _load_per_volume_small_delta(small_delta) is not None and os.path.isfile(pa_sdelta_path):
        return np.loadtxt(pa_sdelta_path).astype(float)
    if isinstance(small_delta, (str, os.PathLike)):
        return float(np.loadtxt(small_delta)) if os.path.isfile(small_delta) else float(small_delta)
    if np.isscalar(small_delta) or np.ndim(small_delta) == 0:
        return float(small_delta)
    return np.asarray(small_delta, dtype=float)


def _normalize_bvalues_units(bvalues):
    """Ensure b-values are in ms/µm², converting from s/mm² with a warning if max(b) > 100."""
    bvals = np.asarray(bvalues, dtype=float).copy()
    if bvals.size > 0 and np.nanmax(bvals) > 100.0:
        warnings.warn(
            "b-values provided are suspiciously high (max > 100). Expected units are ms/µm² "
            "(not s/mm²). Dividing b-values by 1000 to convert from s/mm² to ms/µm².",
            stacklevel=3,
        )
        logging.warning("b-values max > 100: converting from s/mm² to ms/µm² (dividing by 1000).")
        bvals = bvals / 1000.0
    return bvals


def clean_bvalues(bvals_path, out_bvals_path, b0_threshold=0.01, b_tol=0.05):
    """Snap jittered scanner b-values into clean nominal shells and write a new `.bval` file.

    Use this optional preprocessing helper **before** calling `estimate_model` when raw
    scanner b-values contain minor imaging/crusher cross-term jitter (e.g. `b = 5 s/mm²`
    for nominal `b = 0`, or `995 / 1000 / 1005 s/mm²` for a `b = 1 ms/µm²` shell).
    The main `powder_average` and `normalize_sigma` pipelines perform exact `b == 0` and
    `np.unique(b)` matching without silent merging.

    Parameters
    ----------
    bvals_path : str
        Path to the input 1D `.bval` text file (in `ms/µm²`; converted from `s/mm²` if max > 100).
    out_bvals_path : str
        Path where the cleaned `.bval` file (in `ms/µm²`) will be written.
    b0_threshold : float, optional
        Volumes with `b <= b0_threshold` (in `ms/µm²`) are snapped to `0.0`. Set to `0.0`
        to keep only exact zeros as `b = 0`. Default is `0.01` (`10 s/mm²`).
    b_tol : float, optional
        Maximum spread (in `ms/µm²`) within which distinct nonzero b-values are grouped
        to their cluster mean. Set to `0.0` to disable shell grouping. Default is `0.05`.

    Returns
    -------
    out_bvals_path : str
        Path to the saved cleaned `.bval` file.
    """
    bvalues = _normalize_bvalues_units(np.loadtxt(bvals_path).astype(float))
    cleaned = bvalues.copy()

    # Snap near-zero b-values to exact 0.0
    is_b0 = cleaned <= float(b0_threshold)
    nonzero_b0 = np.sort(np.unique(cleaned[is_b0 & (cleaned > 0.0)]))
    if nonzero_b0.size > 0:
        logging.info(
            f"clean_bvalues: snapping {int(np.sum(is_b0 & (cleaned > 0.0)))} volume(s) with "
            f"b={np.round(nonzero_b0, 4).tolist()} ms/µm² (<= {b0_threshold}) to 0.0."
        )
        cleaned[is_b0] = 0.0

    # Group jittered nonzero shells within b_tol to their cluster mean
    nonzero_mask = cleaned > 0.0
    if b_tol is not None and b_tol > 0.0 and np.any(nonzero_mask):
        unique_b = np.sort(np.unique(cleaned[nonzero_mask]))
        clusters = []
        anchor = unique_b[0]
        current = [anchor]
        for b in unique_b[1:]:
            if (b - anchor) <= b_tol:
                current.append(b)
            else:
                clusters.append(current)
                anchor = b
                current = [b]
        clusters.append(current)

        for cl in clusters:
            sel = nonzero_mask & (cleaned >= cl[0]) & (cleaned <= cl[-1])
            mean_b = float(np.mean(cleaned[sel]))
            if len(cl) > 1:
                logging.info(
                    f"clean_bvalues: grouping {np.round(cl, 4).tolist()} ms/µm² -> {mean_b:.4f} ms/µm² "
                    f"({int(np.sum(sel))} volumes, b_tol={b_tol})."
                )
            cleaned[sel] = mean_b

    out_dir = os.path.dirname(os.path.abspath(out_bvals_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.savetxt(out_bvals_path, cleaned, fmt='%.4f')
    logging.info(f"clean_bvalues: wrote cleaned b-values to {out_bvals_path}")
    return out_bvals_path


def powder_average(
    dwi_path,
    bvals_path,
    delta_path,
    mask_path,
    out_path,
    small_delta=None,
    debug=False,
):
    """
    Compute the powder average of the diffusion-weighted images.

    Note: Magnitude volumes are averaged without prior Rician debiasing because
    Rician noise floor correction is handled in the forward model (`*RiceMean`)
    under the quasi-isotropic gray matter assumption. Do not pre-debias the
    input DWI if using `estimate_model` (use `estimate_model_noiseless` for
    real-valued / phase-corrected or already debiased data).

    Parameters
    ----------
    dwi_path : str
        Path to the preprocessed signals.
    bvals_path : str
        Path to the b-values (in ms/µm²) txt file.
    delta_path : str
        Path to the Δ / big delta (in ms) txt file.
    mask_path : str
        Path to the mask.
    out_path : str
        Path to the output folder.
    debug : bool, optional
        If True, print debug information. The default is False.

    Returns
    -------
    powder_average_filename : str
        Path to the powder average image.
    updated_bvals_path : str
        Path to the updated b-values (in ms/µm²) txt file.
    updated_delta_path : str
        Path to the updated Δ / big delta (in ms) txt file.
    """

    powder_average_filename = f'{out_path}/powderaverage_dwi.nii.gz'
    updated_bvals_path = f'{out_path}/powderaverage.bval'
    updated_delta_path = f'{out_path}/powderaverage.delta'
    updated_sdelta_path = f'{out_path}/powderaverage.sdelta'
    updated_mask_path = f'{out_path}/updated_mask.nii.gz'

    sdeltavalues = _load_per_volume_small_delta(small_delta)

    compute_powder_average = False
    # If one or more files are missing, compute the powder average
    # Check powder average file
    if not os.path.isfile(powder_average_filename):
        compute_powder_average = True
    # Check b-values file
    if not os.path.isfile(updated_bvals_path):
        compute_powder_average = True
    # Check delta file
    if not os.path.isfile(updated_delta_path):
        compute_powder_average = True
    # Check sdelta file if per-volume small_delta was provided
    if sdeltavalues is not None and not os.path.isfile(updated_sdelta_path):
        compute_powder_average = True
    # Check mask file
    if not os.path.isfile(updated_mask_path):
        compute_powder_average = True

    if compute_powder_average:
        # Re-split the image into different diffusion times
        dwi_image_nii = nib.load(dwi_path)
        dwi_image = dwi_image_nii.get_fdata()
        aff, hdr = dwi_image_nii.affine, dwi_image_nii.header
        deltavalues = np.loadtxt(delta_path).astype(float)
        bvalues = _normalize_bvalues_units(np.loadtxt(bvals_path).astype(float))
        is_b0 = bvalues == 0.0
        nonzero_mask = ~is_b0
        # Initialize powder average image, b-values and diffusion times
        pa_image = []
        pa_b = []
        pa_delta = []
        pa_sdelta = []

        if sdeltavalues is None:
            for delta in np.unique(deltavalues):
                # Find exact b=0 volumes
                b0_selection = (deltavalues == delta) & is_b0
                nb_of_b0 = int(np.sum(b0_selection))
                if nb_of_b0 == 0:
                    raise ValueError(
                        f"No exact b=0 volume found for Delta={delta} ms. "
                        "If your scanner introduces minor b-value jitter (e.g. b=5 s/mm²), "
                        "clean the .bval file first with `clean_bvalues(...)` or `gmsk clean-bvals`."
                    )
                # Compute the mean of all b0 images to have one unique b0 image
                if nb_of_b0 > 1:
                    b0_image = np.mean(dwi_image[..., b0_selection], axis=-1)
                else:
                    b0_image = dwi_image[..., b0_selection][..., 0]
                # Convert eventual negative values
                b0_image = np.abs(b0_image)
                # Replace 0 in b0_image by np.nan
                b0_image[b0_image == 0] = np.nan
                # Put the b0 image, b and delta inside the lists
                pa_image.append((~np.isnan(b0_image)).astype(float))
                pa_b.append(0.0)
                pa_delta.append(delta)
                # Sort the unique (non-zero) b-values per diffusion time
                timing_sel = (deltavalues == delta) & nonzero_mask
                for b in np.sort(np.unique(bvalues[timing_sel])):
                    selection = timing_sel & (bvalues == b)
                    norm_image = np.mean(dwi_image[..., selection], axis=-1)
                    # Compute the normalization inside the mask
                    norm_image = np.divide(norm_image, b0_image)
                    # Add all features to the lists
                    pa_image.append(norm_image)
                    pa_b.append(float(b))
                    pa_delta.append(delta)
        else:
            assert len(sdeltavalues) == len(bvalues), (
                f"small_delta length ({len(sdeltavalues)}) must match number of DWI volumes ({len(bvalues)})."
            )
            unique_timing = sorted(set(zip(deltavalues[nonzero_mask], sdeltavalues[nonzero_mask], strict=True)))
            for delta, sdelta in unique_timing:
                # Prefer b0 volumes matching both (Delta, delta); fall back to matching Delta alone
                b0_selection = (deltavalues == delta) & (sdeltavalues == sdelta) & is_b0
                if np.sum(b0_selection) == 0:
                    b0_selection = (deltavalues == delta) & is_b0
                nb_of_b0 = int(np.sum(b0_selection))
                if nb_of_b0 == 0:
                    raise ValueError(
                        f"No exact b=0 volume found for Delta={delta} ms, small_delta={sdelta} ms. "
                        "If your scanner introduces minor b-value jitter, clean the .bval file first "
                        "with `clean_bvalues(...)` or `gmsk clean-bvals`."
                    )
                if nb_of_b0 > 1:
                    b0_image = np.mean(dwi_image[..., b0_selection], axis=-1)
                else:
                    b0_image = dwi_image[..., b0_selection][..., 0]
                b0_image = np.abs(b0_image)
                b0_image[b0_image == 0] = np.nan
                pa_image.append((~np.isnan(b0_image)).astype(float))
                pa_b.append(0.0)
                pa_delta.append(delta)
                pa_sdelta.append(sdelta)
                timing_sel = (deltavalues == delta) & (sdeltavalues == sdelta) & nonzero_mask
                for b in np.sort(np.unique(bvalues[timing_sel])):
                    selection = timing_sel & (bvalues == b)
                    norm_image = np.divide(np.mean(dwi_image[..., selection], axis=-1), b0_image)
                    pa_image.append(norm_image)
                    pa_b.append(float(b))
                    pa_delta.append(delta)
                    pa_sdelta.append(sdelta)
        # Convert the list of powder averaged images into numpy array
        pa_image = np.stack(pa_image, axis=-1)

        # APPLY MASK AND UPDATE MASK WITH NAN VALUES FROM THE POWDER AVERAGED IMAGE
        # Convert the mask into booleans
        if mask_path is not None:
            mask = np.squeeze(nib.load(mask_path).get_fdata())
        else:
            mask = np.ones(dwi_image.shape[:-1])
        # threshold for the mask (coulb also be 0.33)
        # If you touch it, please change it also in save_parameters.py
        mask_threshold = 0
        # Make sure the mask is the intersection between the original mask
        # and where the powder averaged image is not NaN
        bool_mask = (mask > mask_threshold) & (~np.any(np.isnan(pa_image), axis=-1))
        # Replace values in pa_image outside of the mask by NaN
        pa_image[~bool_mask, :] = np.nan
        # Get rid of extreme values
        pa_image = np.clip(pa_image, 0, 1)

        # Save the powder averaged image with all b-values including b0s
        if debug:
            logging.info("Sanity check")
            logging.info(f"Image with b0s shape : {pa_image.shape}")
            powder_average_including_b0_nii = nib.Nifti1Image(pa_image, affine=aff, header=hdr)
            powder_average_including_b0_filename = f'{out_path}/powderaverage_incl_b0_dwi.nii.gz'
            nib.save(powder_average_including_b0_nii, powder_average_including_b0_filename)

        # Save without the b = 0 ms/µm² images
        without_b0 = np.array(pa_b) != 0
        pa_img_no_b0 = pa_image[..., without_b0]
        pa_b_no_b0 = np.array(pa_b)[without_b0]
        pa_delta_no_b0 = np.array(pa_delta)[without_b0]
        powder_average_nii = nib.Nifti1Image(pa_img_no_b0, affine=aff, header=hdr)
        bool_mask_nii = nib.Nifti1Image(bool_mask, affine=aff, header=hdr)
        nib.save(powder_average_nii, powder_average_filename)
        nib.save(bool_mask_nii, updated_mask_path)
        if debug:
            logging.info(
                f"Without b0s, image shape : {pa_img_no_b0.shape}  with maximum value of {np.nanmax(pa_img_no_b0)}"
            )
            logging.info(f"b-values :{pa_b_no_b0}")
            logging.info(f"delta values :{pa_delta_no_b0}")

        # Save b-values and diffusion times
        np.savetxt(updated_bvals_path, pa_b_no_b0, fmt='%1.3f')
        np.savetxt(updated_delta_path, pa_delta_no_b0, fmt='%1.3f')
        if sdeltavalues is not None:
            pa_sdelta_no_b0 = np.array(pa_sdelta)[without_b0]
            np.savetxt(updated_sdelta_path, pa_sdelta_no_b0, fmt='%1.3f')

        logging.info("Powder average finished !")

    else:
        logging.info(
            "Powder average already computed, skipping this step. If you want to recompute it, please delete the existing files."
        )

    return powder_average_filename, updated_bvals_path, updated_delta_path, updated_mask_path


def normalize_sigma(dwi_path, lowb_noisemap_path, bvals_path, out_path):
    """
    Normalize the noisemap by the b0 image

    Parameters
    ----------
    dwi_path : str
        Path to the dwi image
    lowb_noisemap_path : str
        Path to the lowb noisemap
    bvals_path : str
        Path to the b-values file
    out_path : str
        Path to the output folder

    Returns
    -------
    normalized_sigma_filename : str
    """
    normalized_sigma_filename = f'{out_path}/normalized_sigma.nii.gz'

    # Check if the normalized sigma file is already present
    if not os.path.isfile(normalized_sigma_filename):
        dwi_nii = nib.load(dwi_path)
        noisemap_nii = nib.load(lowb_noisemap_path)
        bval = _normalize_bvalues_units(np.loadtxt(bvals_path).astype(float))
        aff, hdr = noisemap_nii.affine, noisemap_nii.header
        b0_mask = bval == 0.0
        if not np.any(b0_mask):
            raise ValueError(
                f"No exact b=0 volume found in {bvals_path}. "
                "If your scanner introduces minor b-value jitter, clean the .bval file first "
                "with `clean_bvalues(...)` or `gmsk clean-bvals`."
            )
        b0 = dwi_nii.get_fdata()[..., b0_mask]
        b0 = np.mean(b0, axis=-1)
        # Load the noisemap
        noisemap = noisemap_nii.get_fdata()
        if noisemap.ndim >= 4:
            noisemap = np.squeeze(noisemap)
        assert noisemap.ndim == 3, "Noisemap should be 3D"
        # Replace the 0 and negative values by NaN in b0
        b0[b0 <= 0] = np.nan
        # Normalize the noisemap (sigma)
        norm_sigma = np.divide(noisemap, b0)
        # Sigma should be strictly higher than 0, we also clip it at 100
        norm_sigma = np.clip(norm_sigma, 1e-9, 100)
        # Replace the NaN values by the lowest value of the noisemap
        norm_sigma[np.isnan(norm_sigma)] = np.nanmin(norm_sigma)
        # Replace the values higher than 99 by NaN
        norm_sigma[norm_sigma > 99] = np.nan
        # Save the normalized sigma map
        normalized_sigma_nii = nib.Nifti1Image(norm_sigma, affine=aff, header=hdr)
        normalized_sigma_filename = f'{out_path}/normalized_sigma.nii.gz'
        nib.save(normalized_sigma_nii, normalized_sigma_filename)

        logging.info("Normalized sigma map saved !")

    else:
        logging.info(
            "Normalized sigma map already computed, skipping this step. If you want to recompute it, please delete the existing file."
        )

    return normalized_sigma_filename


def save_data_as_npz(
    powder_average_filename,
    bvals_path,
    delta_path,
    updated_mask_path,
    out_path,
    normalized_sigma_filename=None,
    small_delta=None,
    debug=False,
):
    """
    Save the powder averaged image, b-values and diffusion times in a npz file

    Parameters
    ----------
    powder_average_filename : str
        Path to the powder-average image
    bvals_path : str
        Path to the b-values file (in ms/µm2)
    delta_path : str
        Path to the diffusion times file (in ms)
    out_path : str
        Path to the output folder
    normalized_sigma_filename : str
        Path to the normalized sigma file
    small_delta : float
        Small delta value in ms
    debug : bool
        If True, print some information for debugging

    Returns
    -------
    powder_average_signal_npz_filename : str
    """
    powder_average_signal_npz_filename = f'{out_path}/powderaverage_signal.npz'
    # Extract the powder-averaged image, b-values and diffusion times
    pa_image_nii = nib.load(powder_average_filename)
    pa_image = np.clip(pa_image_nii.get_fdata(), 0, 1)
    bval = np.loadtxt(bvals_path)
    deltaval = np.loadtxt(delta_path)
    mask = nib.load(updated_mask_path).get_fdata()

    if debug:
        logging.info("Sanity Check")
        logging.info(f"b-values : {bval}")
        logging.info(f"diffusion times : {deltaval}")

    # Initialize the extraction of the signal values where there is no NaN
    mask = mask.astype(bool) & (~np.any(np.isnan(pa_image), axis=-1))
    signal = pa_image[mask, :]

    if debug:
        logging.info(f"Is there any NaN in the signal ? {np.isnan(np.sum(signal))}")
        logging.info(f"Meaningful signal shape : {signal.shape}")
        logging.info(f"Mask shape : {mask.shape}")

    # Resolve powder-averaged small_delta if per-volume small_delta was saved
    pa_sdelta_path = f'{out_path}/powderaverage.sdelta'
    if _load_per_volume_small_delta(small_delta) is not None and os.path.isfile(pa_sdelta_path):
        small_delta_to_save = np.loadtxt(pa_sdelta_path).astype(float)
    elif isinstance(small_delta, (str, os.PathLike)):
        small_delta_to_save = float(np.loadtxt(small_delta)) if os.path.isfile(small_delta) else float(small_delta)
    else:
        small_delta_to_save = small_delta

    if normalized_sigma_filename is not None:
        norm_sigma = nib.load(normalized_sigma_filename).get_fdata()
        norm_sigma = np.clip(norm_sigma, 1e-9, 100)
        if debug:
            logging.info(f"Normalized sigma array shape : {norm_sigma.shape}")
        sigma = norm_sigma[mask]
        np.savez_compressed(
            powder_average_signal_npz_filename,
            signal=signal,
            sigma=sigma,
            b=bval,
            delta=deltaval,
            small_delta=small_delta_to_save,
            mask=mask,
        )
    else:
        np.savez_compressed(
            powder_average_signal_npz_filename,
            signal=signal,
            b=bval,
            delta=deltaval,
            small_delta=small_delta_to_save,
            mask=mask,
        )
    return powder_average_signal_npz_filename
