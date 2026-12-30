"""Evaluate the released BiTransAct checkpoint on the shared gene-level sets."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from BiTransAct_Model import perform_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/best_model.pth")
    parser.add_argument("--stride", type=int, default=5)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    for index in range(10):
        path = ROOT / f"data/gene_level_test_sets/miRAW_Test{index}.txt"
        print(f"Test {index}", flush=True)
        perform_test(path, args.stride, args.checkpoint)


if __name__ == "__main__":
    main()
