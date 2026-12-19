"""`python -m indoorgs ...` = the `indoorgs` command (useful when the Scripts folder is not on PATH)."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
