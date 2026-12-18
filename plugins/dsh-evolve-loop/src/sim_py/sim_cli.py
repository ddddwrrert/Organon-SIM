"""Entry point of the SIM bridge: python -B sim_cli.py <request.json>."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from simcore.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
