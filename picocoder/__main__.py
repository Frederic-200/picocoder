"""Allow `python -m picocoder`."""

from picocoder.main import main

if __name__ == "__main__":
    raise SystemExit(main())
