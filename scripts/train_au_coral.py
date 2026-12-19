"""Train the independent AU-CORAL baseline from a YAML recipe."""
import sys

from au_coral.cli import main

if __name__ == "__main__":
    main(["train", *sys.argv[1:]])
