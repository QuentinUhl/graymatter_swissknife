# SPDX-FileCopyrightText: 2023-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Backward-compatibility re-export of the frozen v1.4.3 SMEX solver.

The canonical location is now :mod:`graymatter_swissknife.models.legacy.scipy_smex_legacy`.
"""

from ...legacy.scipy_smex_legacy import (  # noqa: F401
    broad4,
    expm_2_2,
    expansion,
    legpts,
    smex_jacobian,
    smex_jacobian_concatenated,
    smex_jacobian_concatenated_from_vector,
    smex_jacobian_from_vector,
    smex_optimized_mse_jacobian,
    smex_signal,
    smex_signal_from_vector,
)
