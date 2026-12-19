# SPDX-FileCopyrightText: 2023-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

# Implementation of Non-linear Least Squares (L-BFGS-B default, optional TRF and projected LM)
import logging
import numpy as np
import scipy.optimize as op
from tqdm import tqdm
from joblib import Parallel, delayed, effective_n_jobs

SUPPORTED_OPTIMIZERS = ("l-bfgs-b", "trf", "lm")


def _normalize_optimizer(optimizer):
    opt = "l-bfgs-b" if optimizer is None else str(optimizer).strip().lower()
    if opt == "lbfgsb":
        opt = "l-bfgs-b"
    if opt not in SUPPORTED_OPTIMIZERS:
        raise ValueError(f"Unsupported NLS optimizer '{optimizer}'. Expected one of {SUPPORTED_OPTIMIZERS}.")
    return opt


def _prepare_initial_point(microstruct_model, nls_param_lim, initial_gt, rng=None):
    n_params = microstruct_model.n_params
    uniform = rng.uniform if rng is not None else np.random.uniform
    if initial_gt is not None:
        x_0 = np.array(initial_gt, dtype=float, copy=True)
    else:
        x_0 = np.empty((n_params,), dtype=float)
        for ind_p in range(n_params):
            x_0[ind_p] = uniform(nls_param_lim[ind_p][0], nls_param_lim[ind_p][1])
        for constraint in microstruct_model.constraints:
            x_0 = constraint(x_0)

    if np.any(np.isnan(x_0)) | np.any(np.isinf(x_0)):
        x_0 = np.empty((n_params,), dtype=float)
        for ind_p in range(n_params):
            x_0[ind_p] = uniform(nls_param_lim[ind_p][0], nls_param_lim[ind_p][1])
        for constraint in microstruct_model.constraints:
            x_0 = constraint(x_0)
    return x_0


def _split_free_fixed(microstruct_model, nls_param_lim, x_0):
    """Split parameters into free vs fixed (fixed when lb >= ub or sigma in noise-corrected models)."""
    n_params = microstruct_model.n_params
    free_idx, fixed_idx, fixed_vals = [], [], []
    has_nc = bool(getattr(microstruct_model, "has_noise_correction", False))
    for p in range(n_params):
        is_sigma = has_nc and (p == n_params - 1)
        is_fixed = nls_param_lim[p][0] >= nls_param_lim[p][1]
        if is_sigma or is_fixed:
            fixed_idx.append(p)
            fixed_vals.append(float(x_0[p]) if is_sigma else float(nls_param_lim[p][0]))
        else:
            free_idx.append(p)
    return (
        np.array(free_idx, dtype=int),
        np.array(fixed_idx, dtype=int),
        np.array(fixed_vals, dtype=float),
    )


def _solve_trf(target_signal, microstruct_model, acq_param, nls_param_lim, x_0):
    """Bounded Trust-Region Reflective (TRF) non-linear least squares."""
    n_params = microstruct_model.n_params
    free_idx, fixed_idx, fixed_vals = _split_free_fixed(microstruct_model, nls_param_lim, x_0)
    if len(free_idx) == 0:
        return x_0.copy()

    lb = np.array([nls_param_lim[p][0] for p in free_idx], dtype=float)
    ub = np.array([nls_param_lim[p][1] for p in free_idx], dtype=float)
    x0_free = np.clip(x_0[free_idx], lb, ub)

    def _assemble(xf):
        x_full = np.empty(n_params, dtype=float)
        x_full[free_idx] = xf
        x_full[fixed_idx] = fixed_vals
        return x_full

    def res_fun(xf):
        pred = microstruct_model.get_signal(_assemble(xf), acq_param)
        r = (pred - target_signal).ravel()
        if not np.all(np.isfinite(r)):
            r = np.nan_to_num(r, nan=1e3, posinf=1e3, neginf=-1e3)
        return r

    jac_fun = "2-point"
    if hasattr(microstruct_model, "get_jacobian"):
        # Verify get_jacobian actually returns an array (some models return None)
        test_j = microstruct_model.get_jacobian(_assemble(x0_free), acq_param)
        if test_j is not None:

            def jac_fun(xf):
                j = microstruct_model.get_jacobian(_assemble(xf), acq_param)
                jf = j.reshape(-1, n_params)[:, free_idx]
                if not np.all(np.isfinite(jf)):
                    jf = np.nan_to_num(jf, nan=0.0, posinf=1e3, neginf=-1e3)
                return jf

    result = op.least_squares(
        fun=res_fun,
        x0=x0_free,
        jac=jac_fun,
        bounds=(lb, ub),
        method="trf",
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
        max_nfev=150,
    )
    return _assemble(result.x)


def _solve_projected_lm(target_signal, microstruct_model, acq_param, nls_param_lim, x_0, max_iter=50):
    """Projected Levenberg-Marquardt (Gauss-Newton) respecting box bounds and fixed parameters."""
    n_params = microstruct_model.n_params
    free_idx, fixed_idx, fixed_vals = _split_free_fixed(microstruct_model, nls_param_lim, x_0)
    if len(free_idx) == 0:
        return x_0.copy()

    lb = np.array([nls_param_lim[p][0] for p in free_idx], dtype=float)
    ub = np.array([nls_param_lim[p][1] for p in free_idx], dtype=float)
    xf = np.clip(x_0[free_idx], lb, ub)
    nf = len(free_idx)

    def _assemble(xv):
        x_full = np.empty(n_params, dtype=float)
        x_full[free_idx] = xv
        x_full[fixed_idx] = fixed_vals
        return x_full

    def _resid(xv):
        pred = microstruct_model.get_signal(_assemble(xv), acq_param)
        return np.nan_to_num((pred - target_signal).ravel(), nan=1e3, posinf=1e3, neginf=-1e3)

    use_analytic_jac = (
        hasattr(microstruct_model, "get_jacobian")
        and microstruct_model.get_jacobian(_assemble(xf), acq_param) is not None
    )

    def _jac(xv):
        if use_analytic_jac:
            j = microstruct_model.get_jacobian(_assemble(xv), acq_param).reshape(-1, n_params)[:, free_idx]
            return np.nan_to_num(j, nan=0.0, posinf=1e3, neginf=-1e3)
        r0 = _resid(xv)
        J = np.empty((len(r0), nf), dtype=float)
        for k in range(nf):
            h = max(1e-6, 1e-5 * abs(xv[k]))
            xp = xv.copy()
            xm = xv.copy()
            xp[k] = min(ub[k], xv[k] + h)
            xm[k] = max(lb[k], xv[k] - h)
            denom = xp[k] - xm[k]
            J[:, k] = (_resid(xp) - _resid(xm)) / denom if denom > 1e-12 else 0.0
        return J

    r = _resid(xf)
    cost = float(np.dot(r, r))
    J = _jac(xf)
    lam = 1e-3

    for _ in range(max_iter):
        JTJ = J.T @ J
        g = -(J.T @ r)
        diag = np.maximum(np.diag(JTJ), 1e-6)
        accepted = False
        for _ in range(8):
            A = JTJ + lam * np.diag(diag)
            try:
                step = np.linalg.solve(A, g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            xf_try = np.clip(xf + step, lb, ub)
            if np.max(np.abs(xf_try - xf) / (1.0 + np.abs(xf))) < 1e-10:
                return _assemble(xf)
            r_try = _resid(xf_try)
            c_try = float(np.dot(r_try, r_try))
            if c_try < cost:
                dc = cost - c_try
                xf, r, cost = xf_try, r_try, c_try
                J = _jac(xf)
                lam = max(lam * 0.3, 1e-9)
                accepted = True
                if dc <= 1e-12 * (cost + 1e-12):
                    return _assemble(xf)
                break
            lam = min(lam * 5.0, 1e8)
        if not accepted:
            break

    return _assemble(xf)


####################################################################
# Parallelized NLS
####################################################################


def nls_loop(
    target_signal,
    microstruct_model,
    acq_param,
    nls_param_lim,
    initial_gt=None,
    optimizer='l-bfgs-b',
    rng=None,
):
    """
    Non-linear least squares algorithm for a single ground truth.
    :param target_signal: signal for all b-values (shells) and diffusion times (Deltas)
    :param microstruct_model: microstructure model
    :param acq_param: acquisition parameters
    :param nls_param_lim: bounds for the estimation in the non-linear least squares algorithm
    :param initial_gt: the initial ground truth to start the optimization from. If None, random initializations are used.
    :param optimizer: optimization backend: 'l-bfgs-b' (default), 'trf' (Trust-Region Reflective),
        or 'lm' (projected Levenberg-Marquardt).
    :param rng: optional numpy.random.Generator for reproducible random fallback initialization.
    :return: x_sol: estimated ground truth
    :return: x_0: initial ground truth
    """
    opt = _normalize_optimizer(optimizer)
    x_0 = _prepare_initial_point(microstruct_model, nls_param_lim, initial_gt, rng=rng)

    if opt == "trf":
        x_sol = _solve_trf(target_signal, microstruct_model, acq_param, nls_param_lim, x_0)
        return [x_sol, x_0]
    if opt == "lm":
        x_sol = _solve_projected_lm(target_signal, microstruct_model, acq_param, nls_param_lim, x_0)
        return [x_sol, x_0]

    # Default: L-BFGS-B
    if hasattr(microstruct_model, 'get_mse_and_jacobian'):
        fun_and_jac = lambda x: microstruct_model.get_mse_and_jacobian(x, acq_param, target_signal)
        result = op.minimize(fun=fun_and_jac, x0=x_0, method='L-BFGS-B', jac=True, bounds=nls_param_lim, tol=1e-14)
    elif hasattr(microstruct_model, 'get_mse_jacobian'):
        optim_fun = lambda x: np.sum(np.square(microstruct_model.get_signal(x, acq_param) - target_signal))
        fun_jac = lambda x: microstruct_model.get_mse_jacobian(x, acq_param, target_signal)
        result = op.minimize(fun=optim_fun, x0=x_0, method='L-BFGS-B', jac=fun_jac, bounds=nls_param_lim, tol=1e-14)
    else:
        optim_fun = lambda x: np.sum(np.square(microstruct_model.get_signal(x, acq_param) - target_signal))
        result = op.minimize(fun=optim_fun, x0=x_0, method='L-BFGS-B', bounds=nls_param_lim, tol=1e-14)
    x_sol = result.x
    return [x_sol, x_0]


def _nls_chunk_worker(
    signal_chunk,
    initial_gt_chunk,
    microstruct_model,
    acq_param,
    nls_param_lim,
    max_nls_verif,
    opt,
    chunk_seeds,
):
    """Run verified NLS on a contiguous slice of voxels inside a single worker process."""
    m = len(signal_chunk)
    n_params = microstruct_model.n_params
    sol_chunk = np.empty((m, n_params), dtype=np.float64)
    x0_chunk = np.empty((m, n_params), dtype=np.float64)
    verif_failed = 0
    for j in range(m):
        init_j = None if initial_gt_chunk is None else initial_gt_chunk[j]
        rng_j = np.random.default_rng(int(chunk_seeds[j])) if chunk_seeds is not None else None
        res_sol, res_x0, failed = nls_loop_verified(
            signal_chunk[j],
            microstruct_model,
            acq_param,
            nls_param_lim,
            init_j,
            max_nls_verif,
            opt,
            rng=rng_j,
        )
        sol_chunk[j] = res_sol
        x0_chunk[j] = res_x0
        verif_failed += failed
    return sol_chunk, x0_chunk, verif_failed


def nls_parallel(
    signal,
    N,
    microstruct_model,
    acq_param,
    nls_param_lim,
    max_nls_verif=5,
    initial_gt=None,
    n_cores=-1,
    optimizer='l-bfgs-b',
    seed=None,
):
    """Parallelized Non-Linear Least Squares parameter estimation across voxels.

    Parameters
    ----------
    signal : ndarray, shape (N, n_acq)
        Powder-averaged DWI signals for each voxel across all `(b, Delta)` shells.
    N : int
        Number of voxels to estimate.
    microstruct_model : MicroStructModel
        Instantiated microstructure model providing `get_signal` and `get_jacobian` / `get_mse_jacobian`.
    acq_param : AcquisitionParameters
        Acquisition protocol (`b`, `delta`, `small_delta`).
    nls_param_lim : array_like, shape (n_params, 2)
        Lower and upper parameter bounds for optimization.
    max_nls_verif : int, optional
        Maximum number of optimization attempts per voxel when a parameter hits a bound.
        Always retains the lowest-MSE solution across attempts. Default is 5.
    initial_gt : ndarray or None, optional
        Initial parameter guesses of shape `(N, n_params)`. If `None`, random initializations
        within `nls_param_lim` are drawn.
    n_cores : int, optional
        Number of CPU cores for `joblib.Parallel` (`-1` uses all available cores). Default is -1.
    optimizer : {'l-bfgs-b', 'trf', 'lm'}, optional
        Optimization backend: `'l-bfgs-b'` (default), `'trf'` (Trust-Region Reflective),
        or `'lm'` (projected Levenberg-Marquardt).
    seed : int or None, optional
        Random seed for deterministic per-voxel fallback initializations and border-touch
        restarts (invariant to `n_cores`). Default is None.

    Returns
    -------
    x_sol : ndarray, shape (N, n_params)
        Estimated microstructure parameters for each voxel.
    x_0 : ndarray, shape (N, n_params)
        Initial parameter vectors corresponding to the best solution.
    """
    opt = _normalize_optimizer(optimizer)
    x_0 = np.empty([N, microstruct_model.n_params], dtype=np.float64)
    x_sol = np.empty([N, microstruct_model.n_params], dtype=np.float64)
    if N == 0:
        return x_sol, x_0

    voxel_seeds = (
        np.random.default_rng(seed).integers(0, 2**63 - 1, size=N, dtype=np.int64) if seed is not None else None
    )

    logging.info(f'Running Parallelized Non-linear Least Squares (optimizer={opt})')
    if hasattr(microstruct_model, 'get_mse_jacobian') or hasattr(microstruct_model, 'get_jacobian'):
        logging.info("Optimization using implemented jacobian.")
    else:
        logging.info("Warning : Jacobian not implemented for this model. Optimization will be slower.")

    eff_jobs = effective_n_jobs(n_cores)
    if eff_jobs <= 1 or N <= 32:
        sol_all, x0_all, verif_failed_count = _nls_chunk_worker(
            signal[:N],
            None if initial_gt is None else initial_gt[:N],
            microstruct_model,
            acq_param,
            nls_param_lim,
            max_nls_verif,
            opt,
            voxel_seeds,
        )
        x_sol[:] = sol_all
        x_0[:] = x0_all
    else:
        n_chunks = min(N, max(eff_jobs * 4, 1))
        edges = np.linspace(0, N, n_chunks + 1, dtype=int)
        slices = [(int(edges[k]), int(edges[k + 1])) for k in range(n_chunks) if edges[k + 1] > edges[k]]
        chunk_results = Parallel(n_jobs=n_cores)(
            delayed(_nls_chunk_worker)(
                signal[i0:i1],
                None if initial_gt is None else initial_gt[i0:i1],
                microstruct_model,
                acq_param,
                nls_param_lim,
                max_nls_verif,
                opt,
                None if voxel_seeds is None else voxel_seeds[i0:i1],
            )
            for i0, i1 in tqdm(slices)
        )
        verif_failed_count = 0
        for (i0, i1), (sol_c, x0_c, failed_c) in zip(slices, chunk_results, strict=True):
            x_sol[i0:i1] = sol_c
            x_0[i0:i1] = x0_c
            verif_failed_count += failed_c

    logging.info(f"Failed {max_nls_verif}-times border verification procedure : {verif_failed_count} out of {N}")
    logging.info('Non-linear Least Squares completed')
    return x_sol, x_0


####################################################################
# Verification of each NLS loop max_nls_verif times
####################################################################


def touch_border(x_sol, nls_param_lim, n_param):
    """
    Check if the NLS algorithm has touched the border of the parameter space.
    """
    for ind_p in range(n_param):
        if nls_param_lim[ind_p][0] != nls_param_lim[ind_p][1]:
            if x_sol[ind_p] == nls_param_lim[ind_p][0] or x_sol[ind_p] == nls_param_lim[ind_p][1]:
                return True
    return False


def nls_loop_verified(
    target_signal,
    microstruct_model,
    acq_param,
    nls_param_lim,
    initial_gt=None,
    max_nls_verif=5,
    optimizer='l-bfgs-b',
    rng=None,
):
    """
    Verification of each NLS loop max_nls_verif times, always keeping the lowest-MSE solution across restarts.
    """

    def _mse(x):
        r = microstruct_model.get_signal(x, acq_param) - target_signal
        val = float(np.sum(np.square(r)))
        return val if np.isfinite(val) else np.inf

    x_sol, x_0 = nls_loop(
        target_signal, microstruct_model, acq_param, nls_param_lim, initial_gt, optimizer=optimizer, rng=rng
    )
    best_x_sol, best_x_0 = x_sol, x_0
    best_mse = _mse(x_sol)

    # Preserve fixed sigma on random restarts when noise correction is enabled
    has_nc = bool(getattr(microstruct_model, "has_noise_correction", False))
    sigma_fixed = x_0[-1] if has_nc else None

    iter_nb = 1
    while touch_border(best_x_sol, nls_param_lim, microstruct_model.n_params) and iter_nb < max_nls_verif:
        restart_init = None
        if has_nc and sigma_fixed is not None:
            restart_init = _prepare_initial_point(microstruct_model, nls_param_lim, None, rng=rng)
            restart_init[-1] = sigma_fixed
        cand_sol, cand_x0 = nls_loop(
            target_signal,
            microstruct_model,
            acq_param,
            nls_param_lim,
            initial_gt=restart_init,
            optimizer=optimizer,
            rng=rng,
        )
        cand_mse = _mse(cand_sol)
        if cand_mse < best_mse:
            best_x_sol, best_x_0, best_mse = cand_sol, cand_x0, cand_mse
        iter_nb += 1

    verif_failed = 1 if touch_border(best_x_sol, nls_param_lim, microstruct_model.n_params) else 0
    return [best_x_sol, best_x_0, verif_failed]
