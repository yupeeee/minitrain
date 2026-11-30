"""Expose the console entry point through python -m."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
