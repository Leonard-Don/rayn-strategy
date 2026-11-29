#!/usr/bin/env python3
"""Validate momentum across market windows."""

if __package__:
    from .multicycle import main
else:
    from multicycle import main


if __name__ == "__main__":
    raise SystemExit(main())
