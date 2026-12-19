# SPDX-FileCopyrightText: 2023-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

from .NEXI import (
    Nexi,
    NexiDot,
    NexiDotRiceMean,
    NexiFoldedNormal,
    NexiRiceMean,
    Smex,
    SmexLegacy,
    SmexRiceMean,
    SmexRiceMeanLegacy,
)
from .SANDI import Sandi, SandiRiceMean
from .SANDIX import Sandix, SandixRiceMean

_MODEL_REGISTRY = {
    'Nexi': Nexi,
    'NexiRiceMean': NexiRiceMean,
    'NexiDot': NexiDot,
    'NexiDotRiceMean': NexiDotRiceMean,
    'NexiFoldedNormal': NexiFoldedNormal,
    'Nexi_Narrow_Pulses_Approximation': Nexi,
    'Nexi_Narrow_Pulses_ApproximationRiceMean': NexiRiceMean,
    'Smex': Smex,
    'SmexRiceMean': SmexRiceMean,
    'SmexLegacy': SmexLegacy,
    'SmexLegacyRiceMean': SmexRiceMeanLegacy,
    'SmexRiceMeanLegacy': SmexRiceMeanLegacy,
    'Nexi_Wide_Pulses': Smex,
    'Nexi_Wide_PulsesRiceMean': SmexRiceMean,
    'Sandi': Sandi,
    'SandiRiceMean': SandiRiceMean,
    'Sandix': Sandix,
    'SandixRiceMean': SandixRiceMean,
}


def find_model(model_name):
    """Find the microstructure model by name."""
    if model_name in ('Gem', 'GemRiceMean', 'GEM', 'GEMRiceMean'):
        raise ValueError(
            f"Model '{model_name}' was removed in v2.0.0 because its exchanging-sphere approximation "
            "is physically inaccurate outside narrow regimes. See README.md for details, or checkout "
            "tag v1.4.3 to reproduce historical runs."
        )
    model_cls = _MODEL_REGISTRY.get(model_name)
    if model_cls is None:
        valid = ', '.join(sorted(_MODEL_REGISTRY.keys()))
        raise ValueError(f"Unknown microstructure model '{model_name}'. Available models: {valid}.")
    return model_cls()
