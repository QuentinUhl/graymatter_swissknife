# SPDX-FileCopyrightText: 2023-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

from ...models.microstructure_models import MicroStructModel
from .functions.scipy_sandi import (
    sandi_jacobian_from_vector,
    sandi_mse_and_jacobian,
    sandi_optimized_mse_jacobian,
    sandi_signal_batch,
    sandi_signal_from_vector,
)

# from models.SANDI.functions.torch_sandi import torch_sandi_signal_from_vector
import numpy as np


class Sandi(MicroStructModel):
    """Soma And Neurite Density Imaging model for diffusion MRI."""

    # Class attributes
    n_params = 5
    param_names = ["Di", "De", "f", "rs", "fs"]
    classic_limits = np.array([[0.1, 3.5], [0.1, 3.5], [0.05, 0.95], [1, 30], [0.05, 0.5]])
    grid_search_nb_points = [10, 8, 7, 10, 6]
    has_noise_correction = False

    def __init__(self, param_lim=classic_limits):
        super().__init__(name='SANDI')
        self.param_lim = np.array(param_lim, dtype=float, copy=True)
        self.constraints = [self.constr_on_diffusivities]

    @staticmethod
    def constr_on_diffusivities(param):
        if np.array(param).ndim == 1:
            # Put Di>De
            if param[0] < param[1]:
                # exchange them
                param[0], param[1] = param[1], param[0]
        elif np.array(param).ndim == 2:
            # Put Di>De
            for iset in range(len(param)):
                # if Di < De of the set iset
                if param[iset, 0] < param[iset, 1]:
                    # exchange them
                    param[iset, 0], param[iset, 1] = param[iset, 1], param[iset, 0]
        else:
            raise ValueError('Wrong dimension of parameters')
        return param

    def set_param_lim(self, param_lim):
        self.param_lim = param_lim

    @classmethod
    def get_signal(cls, parameters, acq_parameters):
        """Get signal from single Ground Truth."""
        return sandi_signal_from_vector(parameters, acq_parameters.b, acq_parameters.delta, acq_parameters.small_delta)

    @classmethod
    def get_signal_batch(cls, parameters_batch, acq_parameters):
        """Fast exact batched signal evaluation for dictionary / grid search."""
        return sandi_signal_batch(parameters_batch, acq_parameters.b, acq_parameters.delta, acq_parameters.small_delta)

    @classmethod
    def get_jacobian(cls, parameters, acq_parameters):
        """Get jacobian from single Ground Truth."""
        signal, jacobian = sandi_jacobian_from_vector(
            parameters, acq_parameters.b, acq_parameters.delta, acq_parameters.small_delta
        )
        return jacobian

    @classmethod
    def get_hessian(cls, parameters, acq_parameters):
        """Get hessian from single Ground Truth."""
        return None

    # Optimized methods for Non-linear Least Squares
    @classmethod
    def get_mse_and_jacobian(cls, parameters, acq_parameters, signal_gt):
        """Compute scalar MSE and its analytical gradient in a single pass."""
        return sandi_mse_and_jacobian(
            parameters,
            acq_parameters.b,
            acq_parameters.delta,
            acq_parameters.small_delta,
            signal_gt,
            acq_parameters.ndim,
        )

    @classmethod
    def get_mse_jacobian(cls, parameters, acq_parameters, signal_gt):
        """Get signal from single Ground Truth."""
        return sandi_optimized_mse_jacobian(
            parameters,
            acq_parameters.b,
            acq_parameters.delta,
            acq_parameters.small_delta,
            signal_gt,
            acq_parameters.ndim,
        )

    # @classmethod
    # def get_torch_signal(cls, parameters, acq_parameters):
    #     """Get signal from single Ground Truth."""
    #     return torch_sandi_signal_from_vector(parameters, acq_parameters.b, acq_parameters.delta, acq_parameters.small_delta)
