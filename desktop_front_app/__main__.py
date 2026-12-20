"""Allow launching the CustomTkinter desktop monitor via `uv run python -m desktop_front_app`."""

from desktop_front_app.main import main

if __name__ == "__main__":
    raise SystemExit(main())
