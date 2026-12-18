"""Keep a record of every experiment, and build the results table from those records.

    python -m minivla.runs table
    python -m minivla.runs speed
    python -m minivla.runs check act_clean200_timed repro_act_clean200
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

RUNS_DIR = Path("runs")
_NOT_PART_OF_THE_DATA = {"quality.jsonl", "overrides.json", ".viewer_cache"}


def dataset_fingerprint(root: Path) -> str:
    """A short id that changes whenever the dataset's contents change."""
    root = Path(root)
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = path.relative_to(root)
        if relative.parts[0] in _NOT_PART_OF_THE_DATA:
            continue
        digest.update(str(relative).encode())
        with open(path, "rb") as f:
            while chunk := f.read(1 << 20):
                digest.update(chunk)
    return digest.hexdigest()[:16]


def _git_commit() -> str | None:
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() or None


def _episode_count(root: Path) -> int | None:
    info = Path(root) / "meta" / "info.json"
    return json.loads(info.read_text()).get("total_episodes") if info.exists() else None


def record_run(run_id: str, kind: str, config: dict, dataset_root: Path, result: dict, runs_dir: Path = RUNS_DIR) -> Path:
    path = Path(runs_dir) / run_id / "run.json"
    if path.exists():
        raise FileExistsError(f"run {run_id!r} is already recorded at {path}; pick a new --run-id")
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": run_id,
        "kind": kind,
        "config": config,
        "dataset": Path(dataset_root).name,
        "dataset_episodes": _episode_count(dataset_root),
        "dataset_fingerprint": dataset_fingerprint(dataset_root),
        "git_commit": _git_commit(),
        "result": result,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path.write_text(json.dumps(record, indent=2))
    return path


def render_table(runs_dir: Path = RUNS_DIR) -> str:
    records = [json.loads(p.read_text()) for p in sorted(Path(runs_dir).glob("*/run.json"))]
    records = [r for r in records if {"successes", "n", "rate", "ci_low", "ci_high"} <= set(r["result"])]
    # Runs on the selection seeds only exist to choose settings; they are listed by `speed`.
    records = [r for r in records if r["config"].get("purpose") != "select"]
    if not records:
        return "(no runs recorded yet)"
    lines = ["| run | 데이터 | 에피소드 수 | 성공 | 성공률 | 95% 구간 |", "|---|---|---|---|---|---|"]
    for r in sorted(records, key=lambda r: r["created_at"]):
        res = r["result"]
        lines.append(
            f"| {r['run_id']} | {r['dataset']} | {r['dataset_episodes']} | {res['successes']}/{res['n']} "
            f"| {res['rate']:.1%} | {res['ci_low']:.1%} – {res['ci_high']:.1%} |"
        )
    return "\n".join(lines)


def render_speed_table(runs_dir: Path = RUNS_DIR) -> str:
    """Inference settings, time per action chunk and success, for the runs that were timed.

    Reported ("확정") rows come first; rows measured on the selection seeds are marked "선택용".
    """
    records = [json.loads(p.read_text()) for p in sorted(Path(runs_dir).glob("*/run.json"))]
    records = [r for r in records if (r["result"].get("timing") or {}).get("chunk_ms_median") is not None and "inference" in r["config"]]
    if not records:
        return "(no timed runs recorded yet)"
    lines = [
        "| run | 모델 | 용도 | 잡음 제거 | 실행 길이 | 묶음당 ms | 제어 1스텝당 ms | 성공 | 95% 구간 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(records, key=lambda r: (r["config"].get("purpose") != "final", r["created_at"])):
        res, timing, inference = r["result"], r["result"]["timing"], r["config"]["inference"]
        denoise = "—" if inference.get("num_steps") is None else inference["num_steps"]
        lines.append(
            f"| {r['run_id']} | {r['config'].get('policy_type', '?')} | {'확정' if r['config'].get('purpose') == 'final' else '선택용'} "
            f"| {denoise} | {inference['n_action_steps']} | {timing['chunk_ms_median']:.0f} | {timing['ms_per_control_step']:.1f} "
            f"| {res['successes']}/{res['n']} | {res['ci_low']:.1%} – {res['ci_high']:.1%} |"
        )
    return "\n".join(lines)


_COUNT = re.compile(r"(?<![\d/])(\d+)/100(?!\d)")
_INTERVAL = re.compile(r"(\d+\.\d)\s*%?\s*[–\-~]\s*(\d+\.\d)\s*%")


def unrecorded_claims(text: str, runs_dir: Path = RUNS_DIR) -> list[str]:
    """Success counts ("67/100") in a document that no recorded run backs up.

    Every count must be the count of some reported run (not of one made to choose settings), and an interval ("57.3% – 75.4%") on the
    same line must be the recorded interval of one of the counts on that line.
    """
    loaded = [json.loads(p.read_text()) for p in sorted(Path(runs_dir).glob("*/run.json"))]
    # Runs on the selection seeds only chose settings; their counts are not results to report.
    records = [r["result"] for r in loaded if r["config"].get("purpose") != "select"]
    recorded = {
        (r["successes"], f"{r['ci_low'] * 100:.1f}", f"{r['ci_high'] * 100:.1f}")
        for r in records if r.get("n") == 100 and "ci_low" in r
    }
    counts = {k for k, _, _ in recorded}
    missing = []
    for number, line in enumerate(text.splitlines(), start=1):
        on_line = [int(k) for k in _COUNT.findall(line)]
        for k in on_line:
            if k not in counts:
                missing.append(f"{number}: {k}/100 is not a recorded result")
        for low, high in _INTERVAL.findall(line) if on_line else []:
            if not any((k, low, high) in recorded for k in on_line):
                shown = ", ".join(f"{k}/100" for k in on_line)
                missing.append(f"{number}: {low}–{high}% is not the interval of {shown}")
    return missing


def _load(run_id: str, runs_dir: Path) -> dict:
    path = Path(runs_dir) / run_id / "run.json"
    if not path.exists():
        raise FileNotFoundError(f"no run {run_id!r} recorded at {path}")
    return json.loads(path.read_text())


def compare_runs(reference_id: str, new_id: str, runs_dir: Path = RUNS_DIR) -> dict:
    """Does a repeated evaluation agree with the recorded one?

    "same": equal success counts. "within": the new rate lies inside the reference's 95% interval.
    "different": outside it. "not_comparable": the two were not run with the same settings,
    the same checkpoint and training, and data with the same fingerprint.
    """
    reference, new = _load(reference_id, runs_dir), _load(new_id, runs_dir)
    a, b = reference["config"], new["config"]
    reasons = [key for key in ("n", "seed", "cube_range", "policy_type", "checkpoint") if a.get(key) != b.get(key)]
    if "inference" in a or "inference" in b:
        if a.get("inference") != b.get("inference"):
            reasons.append("inference")
    elif a.get("n_action_steps") != b.get("n_action_steps"):
        reasons.append("n_action_steps")
    # Not checkpoint_step: a copied checkpoint without its training_state folder cannot report it.
    trained = lambda config: {k: v for k, v in (config.get("training") or {}).items() if k != "checkpoint_step"}
    if trained(a) != trained(b):
        reasons.append("training")
    same_data = reference.get("dataset_fingerprint") is not None and reference.get("dataset_fingerprint") == new.get("dataset_fingerprint")
    if not same_data:
        reasons.append("dataset_fingerprint")
    ref, res = reference["result"], new["result"]
    if reasons:
        verdict = "not_comparable"
    elif res["successes"] == ref["successes"]:
        verdict = "same"
    elif ref["ci_low"] <= res["rate"] <= ref["ci_high"]:
        verdict = "within"
    else:
        verdict = "different"
    return {
        "verdict": verdict,
        "reference": f"{ref['successes']}/{ref['n']}",
        "new": f"{res['successes']}/{res['n']}",
        "reasons": reasons,
        "same_data": same_data,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("table", help="success rates of the reported runs")
    commands.add_parser("speed", help="inference settings and time per chunk of the timed runs")
    check = commands.add_parser("check", help="does a repeated evaluation agree with the recorded one?")
    check.add_argument("reference")
    check.add_argument("new")
    args = parser.parse_args(argv)
    if args.command == "table":
        print(render_table())
    elif args.command == "speed":
        print(render_speed_table())
    else:
        try:
            outcome = compare_runs(args.reference, args.new)
        except FileNotFoundError as error:
            parser.error(str(error))
        because = f" (differs in: {', '.join(outcome['reasons'])})" if outcome["reasons"] else ""
        data = "same data" if outcome["same_data"] else "data fingerprints differ"
        print(f"{outcome['verdict']}: {args.reference} {outcome['reference']} vs {args.new} {outcome['new']}{because}; {data}")
        if outcome["verdict"] not in ("same", "within"):
            sys.exit(1)


if __name__ == "__main__":
    main()
