"""Command-line dispatcher for `graymatter_swissknife` (`gmsk` / `python -m graymatter_swissknife`)."""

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

Run `gmsk <command> --help` for command-specific options.
"""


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
    else:
        print(f"Unknown command '{cmd}'.\n\n{_USAGE}", file=sys.stderr)
        return 2

    run_cmd(rest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
