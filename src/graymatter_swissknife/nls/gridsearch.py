from functools import lru_cache
import itertools
import logging
from typing import Any

from joblib import Parallel, delayed
import numpy as np
from scipy.special import hyp1f1
from tqdm import tqdm

from ..models.noise.folded_normal_mean import folded_normal_mean
from ..models.noise.rice_mean import rice_mean

nb: Any = None
try:
    import numba as _numba

    nb = _numba
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

_RICE_U_MAX = 20.0
_RICE_N_LUT = 4097
_LOG_SCALE_PARAMS = {"t_ex", "rs"}


@lru_cache(maxsize=1)
def _get_rice_hermite_lut():
    """Precompute exact cubic-Hermite lookup table for g(u) = sqrt(pi/2) * 1F1(-1/2, 1, -u^2/2).

    Achieves max relative error < 6e-13 over all u >= 0 when paired with the 4-term
    asymptotic expansion for u >= 20.
    """
    u_grid = np.linspace(0.0, _RICE_U_MAX, _RICE_N_LUT, dtype=np.float64)
    h = _RICE_U_MAX / (_RICE_N_LUT - 1)
    x_grid = -0.5 * u_grid * u_grid
    g_vals = np.ascontiguousarray(np.sqrt(np.pi / 2.0) * hyp1f1(-0.5, 1.0, x_grid), dtype=np.float64)
    gp_h = np.ascontiguousarray(np.sqrt(np.pi / 2.0) * 0.5 * u_grid * hyp1f1(0.5, 2.0, x_grid) * h, dtype=np.float64)
    return g_vals, gp_h, 1.0 / h


def _rice_mean_lut_np(nu, sigma):
    """Fast exact vectorized rice_mean via cubic-Hermite LUT + asymptotic expansion (< 6e-13 rel err)."""
    if sigma == 0.0:
        return nu
    g_vals, gp_h, inv_h = _get_rice_hermite_lut()
    inv_sigma = 1.0 / sigma
    u = np.abs(nu) * inv_sigma
    out = np.empty_like(u, dtype=np.float64)
    m_lut = u < _RICE_U_MAX
    if np.any(m_lut):
        ul = u[m_lut]
        pos = ul * inv_h
        idx = np.minimum(pos.astype(np.int64), _RICE_N_LUT - 2)
        t = pos - idx
        t2 = t * t
        t3 = t2 * t
        out[m_lut] = sigma * (
            (2.0 * t3 - 3.0 * t2 + 1.0) * g_vals[idx]
            + (t3 - 2.0 * t2 + t) * gp_h[idx]
            + (-2.0 * t3 + 3.0 * t2) * g_vals[idx + 1]
            + (t3 - t2) * gp_h[idx + 1]
        )
    if np.any(~m_lut):
        ua = u[~m_lut]
        inv_u2 = 1.0 / (ua * ua)
        out[~m_lut] = (
            sigma * ua * (1.0 + inv_u2 * (0.5 + inv_u2 * (0.125 + inv_u2 * (0.1875 + inv_u2 * (75.0 / 128.0)))))
        )
    return out


if HAS_NUMBA:

    @nb.njit(parallel=True, cache=True, fastmath=False)
    def _noiseless_argmin_batch_nb(sig_2d, dict_2d):
        N_vox = sig_2d.shape[0]
        M = sig_2d.shape[1]
        D = dict_2d.shape[0]
        best_idx = np.empty(N_vox, dtype=np.int64)
        for i in nb.prange(N_vox):
            best_err = 1e300
            best_d = 0
            for d in range(D):
                err = 0.0
                for m in range(M):
                    diff = sig_2d[i, m] - dict_2d[d, m]
                    err += diff * diff
                if err < best_err:
                    best_err = err
                    best_d = d
            best_idx[i] = best_d
        return best_idx

    @nb.njit(parallel=True, cache=True, fastmath=False)
    def _rician_argmin_batch_nb(sig_2d, sigma_1d, dict_2d, g_vals, gp_h, inv_h, u_max, n_lut_m2):
        N_vox = sig_2d.shape[0]
        M = sig_2d.shape[1]
        D = dict_2d.shape[0]
        best_idx = np.empty(N_vox, dtype=np.int64)
        for i in nb.prange(N_vox):
            sig_i = sigma_1d[i]
            best_err = 1e300
            best_d = 0
            if sig_i <= 0.0:
                for d in range(D):
                    err = 0.0
                    for m in range(M):
                        diff = sig_2d[i, m] - dict_2d[d, m]
                        err += diff * diff
                    if err < best_err:
                        best_err = err
                        best_d = d
            else:
                inv_sig = 1.0 / sig_i
                for d in range(D):
                    err = 0.0
                    for m in range(M):
                        nu = dict_2d[d, m]
                        u = abs(nu) * inv_sig
                        if u < u_max:
                            pos = u * inv_h
                            idx = int(pos)
                            if idx > n_lut_m2:
                                idx = n_lut_m2
                            t = pos - idx
                            t2 = t * t
                            t3 = t2 * t
                            pred = sig_i * (
                                (2.0 * t3 - 3.0 * t2 + 1.0) * g_vals[idx]
                                + (t3 - 2.0 * t2 + t) * gp_h[idx]
                                + (-2.0 * t3 + 3.0 * t2) * g_vals[idx + 1]
                                + (t3 - t2) * gp_h[idx + 1]
                            )
                        else:
                            inv_u2 = 1.0 / (u * u)
                            pred = (
                                sig_i
                                * u
                                * (
                                    1.0
                                    + inv_u2 * (0.5 + inv_u2 * (0.125 + inv_u2 * (0.1875 + inv_u2 * (75.0 / 128.0))))
                                )
                            )
                        diff = sig_2d[i, m] - pred
                        err += diff * diff
                    if err < best_err:
                        best_err = err
                        best_d = d
            best_idx[i] = best_d
        return best_idx


def _noiseless_argmin_batch(signal, signal_dict, parameters, use_numba=None):
    """Exact fast noiseless dictionary argmin (fused Numba kernel or chunked BLAS fallback)."""
    nb_estimates = len(signal)
    sig_2d = np.ascontiguousarray(np.asarray(signal, dtype=np.float64).reshape(nb_estimates, -1))
    dict_2d = np.ascontiguousarray(np.asarray(signal_dict, dtype=np.float64).reshape(len(parameters), -1))
    nb_flag = HAS_NUMBA if use_numba is None else (bool(use_numba) and HAS_NUMBA)
    if nb_flag:
        best_idx = _noiseless_argmin_batch_nb(sig_2d, dict_2d)
        return parameters[best_idx].copy()

    dict_norm2 = np.sum(dict_2d * dict_2d, axis=1)
    best_idx = np.empty(nb_estimates, dtype=np.intp)
    chunk = 1024
    for i0 in range(0, nb_estimates, chunk):
        i1 = min(i0 + chunk, nb_estimates)
        scores = dict_norm2[None, :] - 2.0 * (sig_2d[i0:i1] @ dict_2d.T)
        best_idx[i0:i1] = np.argmin(scores, axis=1)
    return parameters[best_idx].copy()


def _rician_argmin_batch(signal, sigma, signal_dict, parameters, use_numba=None):
    """Exact fast Rician dictionary argmin for all voxels (fused Numba LUT or NumPy LUT fallback)."""
    nb_estimates = len(signal)
    sig_2d = np.ascontiguousarray(np.asarray(signal, dtype=np.float64).reshape(nb_estimates, -1))
    dict_2d = np.ascontiguousarray(np.asarray(signal_dict, dtype=np.float64).reshape(len(parameters), -1))
    sigma_1d = np.ascontiguousarray(np.asarray(sigma, dtype=np.float64).ravel())
    g_vals, gp_h, inv_h = _get_rice_hermite_lut()

    nb_flag = HAS_NUMBA if use_numba is None else (bool(use_numba) and HAS_NUMBA)
    if nb_flag:
        best_idx = _rician_argmin_batch_nb(sig_2d, sigma_1d, dict_2d, g_vals, gp_h, inv_h, _RICE_U_MAX, _RICE_N_LUT - 2)
        return parameters[best_idx].copy()

    best_idx = np.empty(nb_estimates, dtype=np.intp)
    for i in range(nb_estimates):
        pred_dict = _rice_mean_lut_np(dict_2d, float(sigma_1d[i]))
        err = np.sum(np.square(sig_2d[i : i + 1] - pred_dict), axis=1)
        best_idx[i] = int(np.argmin(err))
    return parameters[best_idx].copy()


def find_nls_initialization(
    signal, sigma, nb_estimates, acq_param, microstruct_model, grid_search_param_lim, grid_search_nb_points, debug=False
):
    """
    Find the initialization of the Non-linear least squares algorithm.
    :param signal: signal for all b-values (shells) and diffusion times (Deltas)
    :param sigma: noise standard deviation
    :param nb_estimates: number of ground truth to estimate
    :param acq_param: acquisition parameters
    :param microstruct_model: microstructure model
    :param grid_search_param_lim: bounds for the grid search
    :param debug: if True, print debug information
    :return: initial_gt: array of optimized initial ground truths for the NLS algorithm
    """
    # Access to grid search hyperparameters
    n_cores = -1  # multiprocessing.cpu_count()
    overlap = 1  # from 0 to 1 : 0 mean no overlap of the grid ranges, 1 means complete overlap

    # Check that the number of parameters in the grid search and in the model are the same
    assert microstruct_model.n_params == len(grid_search_param_lim), (
        "Number of parameters in the grid search and in the model are different"
    )

    # Define number of moving parameters
    if microstruct_model.has_noise_correction:
        n_moving_param = microstruct_model.n_params - 1  # -1 because sigma is fixed
    else:
        n_moving_param = microstruct_model.n_params

    logging.info(
        f"Initializing first grid search inside :\n{grid_search_param_lim}\nusing model {microstruct_model.name}\n..."
    )

    # Generate the parameter grid combinations (avoiding the limits of the bounds).
    # Positive scale parameters (t_ex, rs) are sampled in log-space for uniform relative resolution.
    param_names_lower = [name.lower() for name in microstruct_model.param_names[:n_moving_param]]
    is_log_param = []
    param_grid = []
    for p in range(n_moving_param):
        lo, hi = float(grid_search_param_lim[p][0]), float(grid_search_param_lim[p][1])
        use_log = (param_names_lower[p] in _LOG_SCALE_PARAMS) and (lo > 0.0) and (hi > lo)
        is_log_param.append(use_log)
        if lo == hi:
            param_grid.append([lo])
        elif use_log:
            param_grid.append(np.geomspace(lo, hi, grid_search_nb_points[p] + 2)[1:-1].tolist())
        else:
            param_grid.append(np.linspace(lo, hi, grid_search_nb_points[p] + 2)[1:-1].tolist())
    parameters = np.array(list(itertools.product(*param_grid)), dtype=np.float64)

    # Filter unphysical Di < De combinations before evaluating the signal dictionary
    if getattr(microstruct_model, "constraints", None) and "di" in param_names_lower and "de" in param_names_lower:
        idx_di = param_names_lower.index("di")
        idx_de = param_names_lower.index("de")
        valid_diff = parameters[:, idx_di] >= parameters[:, idx_de]
        if np.any(valid_diff):
            parameters = np.ascontiguousarray(parameters[valid_diff])
    grid_combinations = [tuple(row) for row in parameters]

    # Generate the non-corrected signal dictionary (or grid)
    if microstruct_model.has_noise_correction:
        non_corrected_model = microstruct_model.non_corrected_model
        logging.info(f"Generating {non_corrected_model.name} signal dictionary")
        if (
            hasattr(non_corrected_model, "get_signal_batch")
            and not getattr(non_corrected_model, "_use_legacy", lambda: False)()
        ):
            signal_dict = non_corrected_model.get_signal_batch(parameters, acq_param)
        else:
            signal_dict = np.array(
                Parallel(n_jobs=n_cores)(
                    delayed(non_corrected_model.get_signal)(params, acq_param) for params in tqdm(grid_combinations)
                )
            )
    else:
        if (
            hasattr(microstruct_model, "get_signal_batch")
            and not getattr(microstruct_model, "_use_legacy", lambda: False)()
        ):
            signal_dict = microstruct_model.get_signal_batch(parameters, acq_param)
        else:
            signal_dict = np.array(
                Parallel(n_jobs=n_cores)(
                    delayed(microstruct_model.get_signal)(params, acq_param) for params in tqdm(grid_combinations)
                )
            )
    if debug:
        logging.info(f"Signal dictionary shape : {signal_dict.shape}")

    # Find the initial ground truth whether the model has a Rician mean correction or not
    logging.info("Extracting initial Ground Truth from dictionary")
    if microstruct_model.has_noise_correction:
        # If the model has noise correction, we need to find the initial GT with the noise correction
        if microstruct_model.name == "NEXI_Folded_Normal":
            # Noise correction case : Folded Normal
            initial_gt = np.array(
                Parallel(n_jobs=n_cores)(
                    delayed(least_square_argmin_folded_normal_corrected)(
                        signal[i], sigma[i], signal_dict, parameters, acq_param.ndim
                    )
                    for i in tqdm(range(nb_estimates))
                )
            )
        else:
            # Noise correction case : Rice noise (fused exact LUT kernel)
            initial_gt = _rician_argmin_batch(signal, sigma, signal_dict, parameters)
        initial_gt = np.hstack((initial_gt, np.array([sigma]).T))
    else:
        initial_gt = _noiseless_argmin_batch(signal, signal_dict, parameters)
    if debug:
        logging.info(f'initial_gt shape : {initial_gt.shape}')

    # Add randomness to the initial GT (multiplicative in log-space for log-sampled params, clamped to bounds)
    for parameter in range(n_moving_param):
        lo, hi = float(grid_search_param_lim[parameter][0]), float(grid_search_param_lim[parameter][1])
        if lo == hi:
            continue
        u = np.random.rand(nb_estimates) - 0.5
        if is_log_param[parameter]:
            log_step = (np.log(hi) - np.log(lo)) / (grid_search_nb_points[parameter] + 1)
            initial_gt[:, parameter] *= np.exp((1 + overlap) * log_step * u)
        else:
            initial_gt[:, parameter] += (1 + overlap) * (hi - lo) / (grid_search_nb_points[parameter] + 1) * u
        initial_gt[:, parameter] = np.clip(initial_gt[:, parameter], lo, hi)

    # Print the first initial ground truth to check
    if debug:
        for p_ind, param_name in enumerate(microstruct_model.param_names):
            logging.info(f'First initial_gt {param_name} : {initial_gt[0, p_ind]}')
    logging.info("First Grid Search completed\n")
    return initial_gt


def least_square_argmin(signal_i, signal_dict, parameters, acq_param_ndim):
    """
    Compute the argmin of the least squares function for a given signal.
    :param signal_i: signal for all b-values (shells) and diffusion times (Deltas)
    :param signal_dict: signal dictionary
    :param parameters: parameters of the signal dictionary
    :param acq_param_ndim: number of dimensions of the acquisition parameters
    :return: argmin of the least squares function
    """
    if acq_param_ndim == 2:
        lstsqr = np.sum(np.square(np.expand_dims(signal_i, axis=0) - signal_dict), axis=(-2, -1))
    elif acq_param_ndim == 1:
        lstsqr = np.sum(np.square(np.expand_dims(signal_i, axis=0) - signal_dict), axis=-1)
    else:
        raise NotImplementedError
    return parameters[np.unravel_index(lstsqr.argmin(), lstsqr.shape)]


def least_square_argmin_rician_corrected(signal_i, sigma_i, initial_signal_dict, parameters, acq_param_ndim):
    """
    Compute the argmin of the least squares function for a given not yet corrected signal and noise level.
    :param signal_i: signal for all b-values (shells) and diffusion times (Deltas)
    :param signal_dict: signal dictionary
    :param parameters: parameters of the signal dictionary
    :param acq_param_ndim: number of dimensions of the acquisition parameters
    :return: argmin of the least squares function
    """
    # Update the signal dictionary with the noise level
    corrected_signal_dict = rice_mean(initial_signal_dict, sigma_i)
    # Compute the argmin of the least squares function
    if acq_param_ndim == 2:
        lstsqr = np.sum(np.square(np.expand_dims(signal_i, axis=0) - corrected_signal_dict), axis=(-2, -1))
    elif acq_param_ndim == 1:
        lstsqr = np.sum(np.square(np.expand_dims(signal_i, axis=0) - corrected_signal_dict), axis=-1)
    else:
        raise NotImplementedError
    return parameters[np.unravel_index(lstsqr.argmin(), lstsqr.shape)]


def least_square_argmin_folded_normal_corrected(signal_i, sigma_i, initial_signal_dict, parameters, acq_param_ndim):
    """
    Compute the argmin of the least squares function for a given not yet corrected signal and noise level.
    :param signal_i: signal for all b-values (shells) and diffusion times (Deltas)
    :param signal_dict: signal dictionary
    :param parameters: parameters of the signal dictionary
    :param acq_param_ndim: number of dimensions of the acquisition parameters
    :return: argmin of the least squares function
    """
    # Update the signal dictionary with the noise level
    corrected_signal_dict = folded_normal_mean(initial_signal_dict, sigma_i)
    # Compute the argmin of the least squares function
    if acq_param_ndim == 2:
        lstsqr = np.sum(np.square(np.expand_dims(signal_i, axis=0) - corrected_signal_dict), axis=(-2, -1))
    elif acq_param_ndim == 1:
        lstsqr = np.sum(np.square(np.expand_dims(signal_i, axis=0) - corrected_signal_dict), axis=-1)
    else:
        raise NotImplementedError
    return parameters[np.unravel_index(lstsqr.argmin(), lstsqr.shape)]
