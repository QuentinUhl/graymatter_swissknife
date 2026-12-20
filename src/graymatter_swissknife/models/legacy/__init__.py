# SPDX-FileCopyrightText: 2023-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Frozen pre-v2.0.0 (`v1.4.3`) SciPy reference implementations.

These modules preserve the original pure-SciPy forward and Jacobian implementations
from ``graymatter_swissknife v1.4.3`` for strict historical reproducibility and
automated equivalence / regression testing against the accelerated ``v2.x`` solvers:

- ``scipy_nexi_legacy``: adaptive ``scipy.integrate.quad_vec`` narrow-pulse NEXI
- ``scipy_nexi_dot_legacy``: adaptive ``quad_vec`` NEXI-Dot
- ``scipy_smex_legacy``: RK45 + 6-term truncated BCH wide-pulse SMEX
- ``scipy_sphere_legacy``: original uncached Murday–Cotts sphere series
- ``rice_mean_legacy``: direct ``scipy.special.hyp1f1`` Rician expectation & Jacobian
- ``scipy_sandi_legacy``: original SANDI implementation
- ``scipy_sandix_legacy``: original SANDIX implementation
"""

from . import (
    rice_mean_legacy,
    scipy_nexi_dot_legacy,
    scipy_nexi_legacy,
    scipy_sandi_legacy,
    scipy_sandix_legacy,
    scipy_smex_legacy,
    scipy_sphere_legacy,
)

__all__ = [
    "rice_mean_legacy",
    "scipy_nexi_dot_legacy",
    "scipy_nexi_legacy",
    "scipy_sandi_legacy",
    "scipy_sandix_legacy",
    "scipy_smex_legacy",
    "scipy_sphere_legacy",
]
