"""Compatibility entry point for the grouped leakage-gate command."""

from producevision360.grouped_leakage_gate import *  # noqa: F401,F403
from producevision360.grouped_leakage_gate import main as _main

if __name__ == "__main__":
    _main()
