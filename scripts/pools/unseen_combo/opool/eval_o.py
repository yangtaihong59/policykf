"""Pin isolated inputs, outputs, and sample count before loading the original evaluator."""

from evaluate import evaluate
from pool_o import CELLS, OUT

if __name__ == "__main__":
    evaluate(CELLS, OUT, OUT / "bench.yaml")
