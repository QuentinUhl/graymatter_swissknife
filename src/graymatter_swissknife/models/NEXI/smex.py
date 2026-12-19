# SPDX-FileCopyrightText: 2023-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from ...models.microstructure_models import MicroStructModel
from .functions.scipy_smex import (
    smex_jacobian_concatenated_from_vector,
    smex_jacobian_from_vector,
    smex_optimized_mse_jacobian,
    smex_signal_batch,
    smex_signal_from_vector,
)
from .functions import scipy_smex_legacy as _legacy


class Smex(MicroStructModel):
    """SMEX / Neurite Exchange Imaging accounting for Finite Pulses model for diffusion MRI.

    Uses the fast exact SMEX-2 solver (`CF4:2` + Pulse-1 symmetrization + exact Frechet Jacobian)
    by default. Pass `backend='legacy'` (or instantiate `SmexLegacy`) to reproduce the original
    pre-v2.0.0 SciPy implementation (`scipy_smex_legacy.py`).
    """

    # Class attributes
    n_params = 4
    param_names = ["t_ex", "Di", "De", "f"]
    classic_limits = np.array([[1, 150], [0.1, 3.5], [0.1, 3.5], [0.1, 0.9]])
    grid_search_nb_points = [12, 10, 8, 8]
    has_noise_correction = False
    _default_backend = "fast"

    def __init__(self, param_lim=classic_limits, backend=None):
        super().__init__(name='SMEX')
        self.param_lim = np.array(param_lim, dtype=float, copy=True)
        self.constraints = [self.constr_on_diffusivities]
        self.backend = self._default_backend if backend is None else str(backend).lower()
        if self.backend not in ("fast", "legacy"):
            raise ValueError(f"Unknown SMEX backend '{self.backend}'. Expected 'fast' or 'legacy'.")

    @staticmethod
    def constr_on_diffusivities(param):
        if np.array(param).ndim == 1:
            if param[1] < param[2]:
                param[1], param[2] = param[2], param[1]
        elif np.array(param).ndim == 2:
            for iset in range(len(param)):
                if param[iset, 1] < param[iset, 2]:
                    param[iset, 1], param[iset, 2] = param[iset, 2], param[iset, 1]
        else:
            raise ValueError('Wrong dimension of parameters')
        return param

    def set_param_lim(self, param_lim):
        self.param_lim = param_lim

    def _use_legacy(self):
        return getattr(self, "backend", self._default_backend) == "legacy"

    def get_signal(self, parameters, acq_parameters):
        """Get signal from single Ground Truth."""
        if self._use_legacy():
            return _legacy.smex_signal_from_vector(
                parameters, acq_parameters.b, acq_parameters.delta, acq_parameters.small_delta
            )
        return smex_signal_from_vector(parameters, acq_parameters.b, acq_parameters.delta, acq_parameters.small_delta)

    def get_signal_batch(self, parameters_batch, acq_parameters):
        """Fast batched signal evaluation for dictionary / grid search (fast backend only)."""
        if self._use_legacy():
            return np.array([self.get_signal(p, acq_parameters) for p in parameters_batch])
        return smex_signal_batch(parameters_batch, acq_parameters.b, acq_parameters.delta, acq_parameters.small_delta)

    def get_jacobian(self, parameters, acq_parameters):
        """Get jacobian from single Ground Truth."""
        if self._use_legacy():
            return _legacy.smex_jacobian_from_vector(
                parameters, acq_parameters.b, acq_parameters.delta, acq_parameters.small_delta
            )
        return smex_jacobian_from_vector(parameters, acq_parameters.b, acq_parameters.delta, acq_parameters.small_delta)

    def get_hessian(self, parameters, acq_parameters):
        return None

    def get_mse_and_jacobian(self, parameters, acq_parameters, signal_gt):
        """Compute scalar MSE and its analytical gradient in a single pass."""
        if self._use_legacy():
            s, jac = _legacy.smex_jacobian_concatenated_from_vector(parameters, acq_parameters)
        else:
            s, jac = smex_jacobian_concatenated_from_vector(parameters, acq_parameters)
        diff = s - signal_gt
        mse = float(np.sum(np.square(diff)))
        if acq_parameters.ndim == 1:
            grad = np.sum(2.0 * jac * diff[..., None], axis=0)
        elif acq_parameters.ndim == 2:
            grad = np.sum(2.0 * jac * diff[..., None], axis=(0, 1))
        else:
            raise NotImplementedError
        return mse, grad

    def get_mse_jacobian(self, parameters, acq_parameters, signal_gt):
        """Get jacobian of Mean Square Error from single Ground Truth."""
        if self._use_legacy():
            return _legacy.smex_optimized_mse_jacobian(parameters, acq_parameters, signal_gt)
        return smex_optimized_mse_jacobian(parameters, acq_parameters, signal_gt)


class SmexLegacy(Smex):
    """Legacy pre-v2.0.0 SciPy SMEX model preserved for reproducibility of published results."""

    _default_backend = "legacy"

    def __init__(self, param_lim=Smex.classic_limits):
        super().__init__(param_lim=param_lim, backend="legacy")
        self.name = 'SMEX_Legacy'
