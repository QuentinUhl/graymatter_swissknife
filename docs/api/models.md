# Models & Core Solvers

Model factory, acquisition parameter container, microstructure model classes, and `NEXI fast` / `SMEX fast` forward & Jacobian functions.

!!! note "Rician Noise-Corrected Variants"
    Every microstructure model class (`Nexi`, `Smex`, `SmexLegacy`, `NexiDot`, `Sandi`, `Sandix`) has a matching `*RiceMean` counterpart (`NexiRiceMean`, `SmexRiceMean`, `SmexRiceMeanLegacy`, `NexiDotRiceMean`, `SandiRiceMean`, `SandixRiceMean`) sharing the exact same interface with normalized noise standard deviation `sigma` appended as the last parameter.

## Model Registry & Acquisition Parameters

::: graymatter_swissknife.models.find_model.find_model

::: graymatter_swissknife.models.parameters.acq_parameters.AcquisitionParameters
    options:
      members:
        - __init__

## Microstructure Model Classes

::: graymatter_swissknife.models.NEXI.nexi.Nexi
    options:
      members:
        - get_signal
        - get_jacobian
        - get_mse_jacobian

::: graymatter_swissknife.models.NEXI.smex.Smex
    options:
      members:
        - __init__
        - get_signal
        - get_signal_batch
        - get_jacobian
        - get_mse_jacobian

::: graymatter_swissknife.models.NEXI.smex.SmexLegacy
    options:
      members:
        - __init__

::: graymatter_swissknife.models.SANDI.sandi.Sandi
    options:
      members:
        - get_signal
        - get_jacobian
        - get_mse_jacobian

::: graymatter_swissknife.models.SANDIX.sandix.Sandix
    options:
      members:
        - get_signal
        - get_jacobian
        - get_mse_jacobian

## Fast Core Functions (`NEXI fast` & `SMEX fast`)

::: graymatter_swissknife.models.NEXI.functions.nexi_fast.nexi_fast_signal

::: graymatter_swissknife.models.NEXI.functions.nexi_fast.nexi_fast_signal_and_jacobian

::: graymatter_swissknife.models.NEXI.functions.nexi_fast.nexi_fast_batch

::: graymatter_swissknife.models.NEXI.functions.smex_fast.smex_fast_signal

::: graymatter_swissknife.models.NEXI.functions.smex_fast.smex_fast_signal_and_jacobian

::: graymatter_swissknife.models.NEXI.functions.smex_fast.smex_fast_batch
