"""Module entry point so ``python -m pyDRTtools`` runs the command-line interface."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
