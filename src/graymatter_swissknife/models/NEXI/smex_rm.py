# SPDX-FileCopyrightText: 2023-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from ...models.microstructure_models import MicroStructModel
from .smex import Smex, SmexLegacy
from .functions.scipy_smex import (
    smex_signal_from_vector,
    smex_jacobian_concatenated_from_vector,
)
from .functions import scipy_smex_legacy as _legacy
from ...models.noise.rice_mean import rice_mean, rice_mean_and_jacobian, broad5


class SmexRiceMean(MicroStructModel):
    """SMEX / Neurite Exchange Imaging accounting for Wide Pulses model for diffusion MRI. Corrected for Rician noise.

    Uses the fast exact SMEX-2 solver by default. Pass `backend='legacy'` (or instantiate
    `SmexRiceMeanLegacy`) to reproduce the original pre-v2.0.0 SciPy implementation.
    """

    # Class attributes
    n_params = 5
    param_names = ["t_ex", "Di", "De", "f", "sigma"]
    classic_limits = np.array([[1, 150], [0.1, 3.5], [0.1, 3.5], [0.1, 0.9], [0, 100]])
    grid_search_nb_points = [12, 10, 8, 8]
    has_noise_correction = True
    non_corrected_model = Smex()
    _default_backend = "fast"

    def __init__(self, param_lim=classic_limits, backend=None):
        super().__init__(name='SMEX_Rice_Mean')
        self.param_lim = np.array(param_lim, dtype=float, copy=True)
        self.constraints = [self.constr_on_diffusivities]
        self.backend = self._default_backend if backend is None else str(backend).lower()
        if self.backend not in ("fast", "legacy"):
            raise ValueError(f"Unknown SMEX backend '{self.backend}'. Expected 'fast' or 'legacy'.")
        self.non_corrected_model = SmexLegacy() if self.backend == "legacy" else Smex()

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
            s = _legacy.smex_signal_from_vector(
                parameters[:4], acq_parameters.b, acq_parameters.delta, acq_parameters.small_delta
            )
        else:
            s = smex_signal_from_vector(
                parameters[:4], acq_parameters.b, acq_parameters.delta, acq_parameters.small_delta
            )
        return rice_mean(s, parameters[4])

    def get_jacobian(self, parameters, acq_parameters):
        """Get jacobian from single Ground Truth."""
        if self._use_legacy():
            nexi_fp_signal_vec, nexi_fp_vec_jac = _legacy.smex_jacobian_concatenated_from_vector(
                parameters[:4], acq_parameters
            )
        else:
            nexi_fp_signal_vec, nexi_fp_vec_jac = smex_jacobian_concatenated_from_vector(parameters[:4], acq_parameters)
        _, nexi_fp_rm_vec_jac = rice_mean_and_jacobian(nexi_fp_signal_vec, parameters[4], dnu=nexi_fp_vec_jac)
        return nexi_fp_rm_vec_jac

    def get_hessian(self, parameters, acq_parameters):
        return None

    def get_mse_and_jacobian(self, parameters, acq_parameters, signal_gt):
        """Compute scalar MSE and its analytical gradient in a single pass."""
        if self._use_legacy():
            nexi_fp_signal_vec, nexi_fp_vec_jac = _legacy.smex_jacobian_concatenated_from_vector(
                parameters[:-1], acq_parameters
            )
        else:
            nexi_fp_signal_vec, nexi_fp_vec_jac = smex_jacobian_concatenated_from_vector(
                parameters[:-1], acq_parameters
            )
        nexi_fp_rm_signal_vec, nexi_fp_rm_vec_jac = rice_mean_and_jacobian(
            nexi_fp_signal_vec, parameters[-1], dnu=nexi_fp_vec_jac
        )
        diff = nexi_fp_rm_signal_vec - signal_gt
        mse = float(np.sum(np.square(diff)))
        if acq_parameters.ndim == 1:
            mse_jacobian = np.sum(2 * nexi_fp_rm_vec_jac * broad5(diff), axis=0)
        elif acq_parameters.ndim == 2:
            mse_jacobian = np.sum(2 * nexi_fp_rm_vec_jac * broad5(diff), axis=(0, 1))
        else:
            raise NotImplementedError
        # Turn last parameter jacobian to 0 to avoid updates
        mse_jacobian[..., -1] = np.zeros_like(mse_jacobian[..., -1])
        return mse, mse_jacobian

    def get_mse_jacobian(self, parameters, acq_parameters, signal_gt):
        """Get jacobian of Mean Square Error from single Ground Truth."""
        _, mse_jacobian = self.get_mse_and_jacobian(parameters, acq_parameters, signal_gt)
        return mse_jacobian


class SmexRiceMeanLegacy(SmexRiceMean):
    """Legacy pre-v2.0.0 SciPy SMEX Rice Mean model preserved for reproducibility of published results."""

    non_corrected_model = SmexLegacy()
    _default_backend = "legacy"

    def __init__(self, param_lim=SmexRiceMean.classic_limits):
        super().__init__(param_lim=param_lim, backend="legacy")
        self.name = 'SMEX_Legacy_Rice_Mean'
