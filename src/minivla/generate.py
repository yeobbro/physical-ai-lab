"""Generate demonstrations with the scripted expert, optionally mixing in known defects.

    python -m minivla.generate --out data/raw_v1 --n 200 --defect-ratio 0.3 --seed 0

Writes a LeRobot dataset to --out, plus labels.jsonl: the ground truth about each
episode (did it succeed, which defect was injected). The quality checker must
never read labels.jsonl; only the code that scores the checker does.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from minivla.dataset_io import write_dataset
from minivla.defects import DEFECT_KINDS, apply_defect
from minivla.env import FPS, MAX_STEPS, make_env
from minivla.episode import Episode
from minivla.expert import ScriptedExpert, rollout

TASK = "pick up the red cylinder"
LABELS_FILE = "labels.jsonl"
_SEEDS_PER_RUN = 10_000  # env seeds for run `seed` are seed*10000 ... seed*10000+9999
_EVAL_SEED_FLOOR = 100_000  # evaluation scenes start here (minivla.evaluate.EVAL_SEED_FLOOR)


def _run_expert(env_seed: int, cube_range: float, offset: np.ndarray | None) -> tuple[Episode, bool]:
    env = make_env(seed=env_seed, cube_range=cube_range)
    try:
        observations, actions, success = rollout(env, ScriptedExpert(env, target_offset=offset), MAX_STEPS)
    finally:
        env.close()
    episode = Episode(
        images=np.stack([obs["image"] for obs in observations]),
        states=np.stack([obs["state"] for obs in observations]),
        actions=np.stack(actions),
        seed=env_seed,
    )
    return episode, success


def plan_defects(n: int, defect_ratio: float, rng: np.random.Generator) -> list[str | None]:
    """Which defect (or None) each episode gets: evenly spread over the kinds, in shuffled positions."""
    n_defects = int(round(n * defect_ratio))
    kinds = [DEFECT_KINDS[i % len(DEFECT_KINDS)] for i in range(n_defects)]
    plan: list[str | None] = kinds + [None] * (n - n_defects)
    rng.shuffle(plan)
    return plan


def _episodes(plan: list[str | None], seed: int, cube_range: float, labels: list[dict]) -> Iterator[Episode]:
    rng = np.random.default_rng(seed)
    next_env_seed = seed * _SEEDS_PER_RUN
    for index, kind in enumerate(plan):
        while True:
            if next_env_seed >= (seed + 1) * _SEEDS_PER_RUN:
                raise RuntimeError("ran out of environment seeds; the expert is failing too often")
            env_seed, next_env_seed = next_env_seed, next_env_seed + 1
            if kind == "fail":
                angle = rng.uniform(0, 2 * np.pi)
                miss = rng.uniform(0.04, 0.07) * np.array([np.cos(angle), np.sin(angle), 0.0])
                episode, success = _run_expert(env_seed, cube_range, miss)
                if not success:
                    break
            else:
                episode, success = _run_expert(env_seed, cube_range, None)
                if success:
                    if kind is not None:
                        episode = apply_defect(episode, kind, rng)
                    break
        labels.append({"episode_index": index, "success": kind != "fail", "defect": kind, "env_seed": env_seed})
        yield episode


def generate(out: Path, n: int, defect_ratio: float, seed: int, cube_range: float = 1.0) -> list[dict]:
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new --out so datasets never get mixed")
    if n <= 0:
        raise ValueError("--n must be at least 1")
    if not 0 <= seed < _EVAL_SEED_FLOOR // _SEEDS_PER_RUN:
        raise ValueError(f"--seed must be 0..{_EVAL_SEED_FLOOR // _SEEDS_PER_RUN - 1}; larger seeds would reuse the evaluation scenes")
    if not 0.0 <= defect_ratio <= 1.0:
        raise ValueError("--defect-ratio must be between 0 and 1")
    plan = plan_defects(n, defect_ratio, np.random.default_rng(seed))
    labels: list[dict] = []
    write_dataset(_episodes(plan, seed, cube_range, labels), out, fps=FPS, task=TASK)
    with open(out / LABELS_FILE, "w") as f:
        for row in labels:
            f.write(json.dumps(row) + "\n")
    return labels


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--defect-ratio", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cube-range", type=float, default=1.0)
    args = parser.parse_args(argv)
    try:
        labels = generate(args.out, args.n, args.defect_ratio, args.seed, args.cube_range)
    except (FileExistsError, ValueError) as error:
        sys.exit(f"error: {error}")
    n_defects = sum(row["defect"] is not None for row in labels)
    print(f"wrote {len(labels)} episodes to {args.out} ({n_defects} with injected defects)")


if __name__ == "__main__":
    main()
