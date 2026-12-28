"""Allow running as `python3 -m lee_carter`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
