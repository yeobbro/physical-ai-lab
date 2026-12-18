"""Check every episode of a dataset, write the verdicts, build a cleaned dataset, or score the checker.

    python -m minivla.quality.run --data data/raw_v1 --out data/cleaned_v1
    python -m minivla.quality.run --data data/holdout_v1 --score
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from minivla.dataset_io import episode_bounds, load_episode, open_dataset, write_dataset
from minivla.quality.checks import QualityReport, Thresholds, check_episode

QUALITY_FILE = "quality.jsonl"
OVERRIDES_FILE = "overrides.json"
DEFAULT_CONFIG = Path("configs/quality.yaml")


def run_checks(root: Path, th: Thresholds) -> list[QualityReport]:
    root = Path(root)
    dataset = open_dataset(root)
    reports = []
    for index, (start, stop) in enumerate(episode_bounds(dataset)):
        reports.append(check_episode(index, load_episode(dataset, start, stop), th))
    with open(root / QUALITY_FILE, "w") as f:
        for report in reports:
            f.write(json.dumps(asdict(report)) + "\n")
    return reports


def read_reports(root: Path) -> list[QualityReport]:
    return [QualityReport(**json.loads(line)) for line in (Path(root) / QUALITY_FILE).read_text().splitlines()]


def apply_overrides(reports: list[QualityReport], overrides_path: Path) -> dict[int, bool]:
    """Final keep/drop decision per episode: a person's verdict, where there is one, wins."""
    decisions = {report.episode_index: report.passed for report in reports}
    overrides_path = Path(overrides_path)
    if overrides_path.exists():
        for key, passed in json.loads(overrides_path.read_text()).items():
            if int(key) in decisions and passed is not None:
                decisions[int(key)] = bool(passed)
    return decisions


def write_cleaned(root: Path, out: Path, decisions: dict[int, bool]) -> int:
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new --out")
    dataset = open_dataset(root)
    bounds = episode_bounds(dataset)
    kept = [i for i in range(len(bounds)) if decisions.get(i, False)]
    if not kept:
        raise ValueError("no episode passed; nothing to write")
    task = dataset[bounds[kept[0]][0]]["task"]
    return write_dataset((load_episode(dataset, *bounds[i]) for i in kept), out, fps=dataset.fps, task=task)


def score_checker(reports: list[QualityReport], labels_path: Path) -> dict:
    """Compare the checker's verdicts with the ground truth written by the generator."""
    truth = {}
    for line in Path(labels_path).read_text().splitlines():
        row = json.loads(line)
        truth[row["episode_index"]] = row["defect"]
    caught: dict[str, list[bool]] = {}
    clean_dropped = []
    for report in reports:
        defect = truth[report.episode_index]
        if defect is None:
            clean_dropped.append(not report.passed)
        else:
            caught.setdefault(defect, []).append(not report.passed)
    all_caught = [flag for flags in caught.values() for flag in flags]
    return {
        "recall": sum(all_caught) / len(all_caught) if all_caught else None,
        "false_positive_rate": sum(clean_dropped) / len(clean_dropped) if clean_dropped else None,
        "per_defect_recall": {kind: sum(flags) / len(flags) for kind, flags in caught.items()},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="write the passing episodes here as a new dataset")
    parser.add_argument("--score", action="store_true", help="compare verdicts with the generator's ground truth")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    if not args.config.exists():
        sys.exit(f"error: thresholds file {args.config} not found; refusing to fall back to other thresholds")
    th = Thresholds.from_yaml(args.config)
    reports = run_checks(args.data, th)
    passed = sum(report.passed for report in reports)
    print(f"checked {len(reports)} episodes: {passed} passed, {len(reports) - passed} rejected")
    if args.score:
        print(json.dumps(score_checker(reports, args.data / "labels.jsonl"), indent=2))
    if args.out:
        try:
            kept = write_cleaned(args.data, args.out, apply_overrides(reports, args.data / OVERRIDES_FILE))
        except (FileExistsError, ValueError) as error:
            sys.exit(f"error: {error}")
        print(f"wrote {kept} episodes to {args.out}")


if __name__ == "__main__":
    main()
