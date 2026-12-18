"""Evaluate the U6-U8 preview, or all 22 cells with --formal."""

from evaluate import evaluate
from generate_u678 import CELLS
from preview import U678

if __name__ == "__main__":
    evaluate(CELLS, U678, U678 / "bench.yaml")
