# SPDX-FileCopyrightText: 2023-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""Command-line dispatcher for `graymatter_swissknife` (`gmsk` / `python -m graymatter_swissknife`)."""

import argparse
import logging
import sys

from .__about__ import __version__

_USAGE = f"""graymatter_swissknife {__version__}

Usage:
  gmsk <command> [options]
  python -m graymatter_swissknife <command> [options]

Commands:
  estimate             Estimate microstructure parameters (Rician noise-floor corrected)
  estimate-noiseless   Estimate microstructure parameters (no noise-floor correction)
  powder-average       Compute powder-averaged signal and normalized noise map only
  clean-bvals          Snap jittered scanner b-values into clean nominal shells (.bval)

Run `gmsk <command> --help` for command-specific options.
"""


def _run_clean_bvals(argv):
    from .powderaverage.powderaverage import clean_bvalues

    parser = argparse.ArgumentParser(
        prog="gmsk clean-bvals",
        description="Snap jittered scanner b-values into clean nominal shells and write a new .bval file.",
    )
    parser.add_argument("bvals_path", help="path to the input .bval file (ms/µm² or s/mm²)")
    parser.add_argument("out_bvals_path", help="path to the cleaned output .bval file (in ms/µm²)")
    parser.add_argument(
        "--b0_threshold",
        type=float,
        default=0.01,
        help="snap volumes with b <= b0_threshold (ms/µm²) to 0.0 (default: 0.01)",
    )
    parser.add_argument(
        "--b_tol",
        type=float,
        default=0.05,
        help="group nonzero b-values within b_tol (ms/µm²) to their mean (default: 0.05; 0 to disable)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    clean_bvalues(args.bvals_path, args.out_bvals_path, b0_threshold=args.b0_threshold, b_tol=args.b_tol)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(_USAGE)
        return 0
    if args[0] in ("-V", "--version"):
        print(f"graymatter_swissknife {__version__}")
        return 0

    cmd, rest = args[0], args[1:]
    if cmd == "estimate":
        from .estimate_model import main as run_cmd
    elif cmd == "estimate-noiseless":
        from .estimate_model_noiseless import main as run_cmd
    elif cmd == "powder-average":
        from .compute_powder_average import main as run_cmd
    elif cmd == "clean-bvals":
        _run_clean_bvals(rest)
        return 0
    else:
        print(f"Unknown command '{cmd}'.\n\n{_USAGE}", file=sys.stderr)
        return 2

    run_cmd(rest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
