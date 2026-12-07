"""Entry point: ``python -m guitar_trainer`` (same as the ``guitar-trainer`` command)."""

import sys

from .app import main

if __name__ == "__main__":
    sys.exit(main())
