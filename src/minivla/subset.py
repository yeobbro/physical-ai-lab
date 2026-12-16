"""Make a smaller dataset from the first N episodes of an existing one.

    python -m minivla.subset --data data/clean_v1 --out data/clean50_v1 --n 50
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from minivla.dataset_io import episode_bounds, open_dataset
from minivla.quality.run import write_cleaned


def take_first(root: Path, out: Path, n: int) -> int:
    if Path(out).exists():
        raise FileExistsError(f"{out} already exists; choose a new --out")
    total = len(episode_bounds(open_dataset(root)))
    if not 1 <= n <= total:
        raise ValueError(f"--n must be between 1 and {total} (the dataset has {total} episodes)")
    return write_cleaned(root, out, {index: True for index in range(n)})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        kept = take_first(args.data, args.out, args.n)
    except (FileExistsError, ValueError) as error:
        sys.exit(f"error: {error}")
    print(f"wrote the first {kept} episodes of {args.data} to {args.out}")


if __name__ == "__main__":
    main()
