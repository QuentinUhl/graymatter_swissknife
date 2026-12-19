from .NEXI import *
from .SANDI import *
from .SANDIX import *


def find_model(model_name):
    """Find the microstructure model."""
    if model_name in ('Gem', 'GemRiceMean', 'GEM', 'GEMRiceMean'):
        raise ValueError(
            f"Model '{model_name}' was removed in v2.0.0 because its exchanging-sphere approximation "
            "is physically inaccurate outside narrow regimes. See README.md for details, or checkout "
            "tag v1.4.3 to reproduce historical runs."
        )
    if model_name == 'Nexi_Wide_Pulses':
        return Smex()
    elif model_name == 'Nexi_Wide_PulsesRiceMean':
        return SmexRiceMean()
    elif model_name in ('SmexLegacyRiceMean', 'SmexRiceMeanLegacy'):
        return SmexRiceMeanLegacy()
    elif model_name == 'Nexi_Narrow_Pulses_Approximation':
        return Nexi()
    elif model_name == 'Nexi_Narrow_Pulses_ApproximationRiceMean':
        return NexiRiceMean()
    else:
        return eval(f'{model_name}()')
