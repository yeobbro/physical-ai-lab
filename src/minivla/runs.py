"""Keep a record of every experiment, and build the results table from those records.

    python -m minivla.runs table
    python -m minivla.runs speed
"""
from __future__ import annotations

import hashlib
import json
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


if __name__ == "__main__":
    if sys.argv[1:] == ["table"]:
        print(render_table())
    elif sys.argv[1:] == ["speed"]:
        print(render_speed_table())
    else:
        sys.exit("usage: python -m minivla.runs table | speed")
