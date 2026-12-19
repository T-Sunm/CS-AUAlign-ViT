"""Evaluate M0 or an AU-CORAL checkpoint and export predictions by ID."""
import sys

from au_coral.cli import main

if __name__ == "__main__":
    main(["evaluate", *sys.argv[1:]])
