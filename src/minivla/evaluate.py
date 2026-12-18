"""Measure how often a policy completes the task in simulation.

    python -m minivla.evaluate --checkpoint outputs/act_clean200/checkpoints/last/pretrained_model \
        --data data/clean_v1 --n 100 --seed 100000 --run-id act_clean200
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import imageio
import numpy as np

from minivla.env import FPS, MAX_STEPS, make_env

HOLD_STEPS = 10  # the object must stay lifted this many control steps to count
EVAL_SEED_FLOOR = 100_000  # demo generation uses env seeds below this
SELECTION_SEED_FLOOR = 200_000  # settings are chosen on seeds from here up, never on the reported ones


@dataclass
class EvalResult:
    successes: int
    n: int
    rate: float
    ci_low: float
    ci_high: float


def wilson_interval(k: int, n: int) -> tuple[float, float]:
    """95% confidence interval for a success rate of k out of n (Wilson score)."""
    if n <= 0:
        raise ValueError("n must be at least 1")
    if not 0 <= k <= n:
        raise ValueError("k must be between 0 and n")
    z = 1.96
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    low = 0.0 if k == 0 else max(0.0, centre - half)
    high = 1.0 if k == n else min(1.0, centre + half)
    return low, high


def evaluate(
    policy_fn: Callable[[dict], np.ndarray],
    n_episodes: int,
    seed: int,
    max_steps: int,
    cube_range: float = 1.0,
    video_dir: Path | None = None,
) -> EvalResult:
    """Run `n_episodes` episodes with env seeds seed, seed+1, ...

    `policy_fn(obs) -> action`. If it has a `reset(env)` method, that is called at
    the start of every episode; if it has a `seed(value)` method, that is called
    first with the episode's env seed, so a policy that draws random numbers
    gives the same episode again on a re-run. An episode succeeds when the object stays lifted
    for HOLD_STEPS consecutive steps.
    """
    successes = 0
    for i in range(n_episodes):
        env = make_env(seed=seed + i, cube_range=cube_range)
        try:
            obs, _ = env.reset()
            if hasattr(policy_fn, "seed"):
                policy_fn.seed(seed + i)
            if hasattr(policy_fn, "reset"):
                policy_fn.reset(env)
            frames = [obs["image"]]
            held = 0
            success = False
            for _ in range(max_steps):
                obs, _, terminated, truncated, info = env.step(policy_fn(obs))
                frames.append(obs["image"])
                held = held + 1 if info["is_success"] else 0
                if held >= HOLD_STEPS:
                    success = True
                    break
                if terminated or truncated:
                    break
        finally:
            env.close()
        successes += success
        if video_dir is not None:
            video_dir = Path(video_dir)
            video_dir.mkdir(parents=True, exist_ok=True)
            name = f"episode_{i:03d}_{'success' if success else 'fail'}.mp4"
            imageio.mimsave(video_dir / name, frames, fps=FPS, macro_block_size=1, pixelformat="yuv420p")
    low, high = wilson_interval(successes, n_episodes)
    return EvalResult(successes, n_episodes, successes / n_episodes, low, high)


_POLICY_CLASSES = {
    "act": ("lerobot.policies.act.modeling_act", "ACTPolicy"),
    "smolvla": ("lerobot.policies.smolvla.modeling_smolvla", "SmolVLAPolicy"),
}


def policy_type(checkpoint: Path) -> str:
    """Which kind of model a checkpoint folder holds, from its config.json."""
    config = Path(checkpoint) / "config.json"
    if not config.exists():
        raise FileNotFoundError(f"{checkpoint} is not a checkpoint (no config.json)")
    return json.loads(config.read_text()).get("type", "unknown")


def check_inference_settings(kind: str, chunk_size: int, n_action_steps: int | None, num_steps: int | None) -> None:
    """Refuse inference settings the model cannot run with, before anything is loaded."""
    if num_steps is not None:
        if kind != "smolvla":
            raise ValueError(f"--num-steps (denoising steps) only applies to smolvla checkpoints, not {kind}")
        if num_steps < 1:
            raise ValueError("--num-steps must be at least 1")
    if n_action_steps is not None and not 1 <= n_action_steps <= chunk_size:
        raise ValueError(f"--n-action-steps must be between 1 and the model's chunk size ({chunk_size})")


class Timed:
    """Wrap a policy and time the calls that compute a new action chunk.

    A chunked policy runs its model on calls 0, n, 2n, ... after each reset and
    hands out queued actions in between; only the first kind is recorded.
    """

    def __init__(self, policy_fn, n_action_steps: int):
        self.policy_fn = policy_fn
        self.n_action_steps = n_action_steps
        self.chunk_seconds: list[float] = []
        self._calls = 0

    def seed(self, value: int) -> None:
        if hasattr(self.policy_fn, "seed"):
            self.policy_fn.seed(value)

    def reset(self, env) -> None:
        self._calls = 0
        if hasattr(self.policy_fn, "reset"):
            self.policy_fn.reset(env)

    def clear(self) -> None:
        self.chunk_seconds = []

    def __call__(self, obs: dict):
        starts_chunk = self._calls % self.n_action_steps == 0
        self._calls += 1
        if not starts_chunk:
            return self.policy_fn(obs)
        start = time.perf_counter()
        action = self.policy_fn(obs)
        self.chunk_seconds.append(time.perf_counter() - start)
        return action


def timing_summary(chunk_seconds: list[float], n_action_steps: int) -> dict:
    """Median and 90th-percentile time per chunk (ms), and the median spread over the steps it covers."""
    if not chunk_seconds:
        return {"chunks": 0, "chunk_ms_median": None, "chunk_ms_p90": None, "ms_per_control_step": None}
    ms = np.asarray(chunk_seconds) * 1000.0
    median = float(np.median(ms))
    return {
        "chunks": len(chunk_seconds),
        "chunk_ms_median": median,
        "chunk_ms_p90": float(np.percentile(ms, 90)),
        "ms_per_control_step": median / n_action_steps,
    }


class TrainedPolicy:
    """A trained LeRobot checkpoint (ACT or SmolVLA) behind the `policy_fn` interface.

    Observations go in under the dataset's own names; the preprocessor saved with
    the checkpoint does any renaming the model needs.
    """

    def __init__(self, checkpoint: Path, task: str, n_action_steps: int | None = None, num_steps: int | None = None):
        kind = policy_type(checkpoint)
        if kind not in _POLICY_CLASSES:
            raise ValueError(f"cannot evaluate a {kind!r} checkpoint; supported: {', '.join(_POLICY_CLASSES)}")
        saved = json.loads((Path(checkpoint) / "config.json").read_text())
        check_inference_settings(kind, saved["chunk_size"], n_action_steps, num_steps)
        import importlib

        import torch
        from lerobot.policies.factory import make_pre_post_processors

        from minivla.dataset_io import IMAGE_KEY

        module, name = _POLICY_CLASSES[kind]
        self._torch = torch
        self.kind = kind
        self.policy = getattr(importlib.import_module(module), name).from_pretrained(str(checkpoint))
        if n_action_steps is not None:
            self.policy.config.n_action_steps = n_action_steps
        if num_steps is not None:
            self.policy.config.num_steps = num_steps
        self.inference = {
            "n_action_steps": self.policy.config.n_action_steps,
            "num_steps": self.policy.config.num_steps if kind == "smolvla" else None,
            "chunk_size": self.policy.config.chunk_size,
        }
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=str(checkpoint))
        self.image_key = IMAGE_KEY
        self.task = task

    def seed(self, value: int) -> None:
        """SmolVLA starts every action chunk from random noise; fix it per episode."""
        self._torch.manual_seed(value)

    def reset(self, env) -> None:
        self.policy.reset()

    def __call__(self, obs: dict) -> np.ndarray:
        torch = self._torch
        batch = {
            self.image_key: torch.from_numpy(obs["image"]).permute(2, 0, 1).float() / 255.0,
            "observation.state": torch.from_numpy(obs["state"]),
            "task": self.task,
        }
        with torch.no_grad():
            action = self.post(self.policy.select_action(self.pre(batch)))
        return action.squeeze(0).cpu().numpy().astype(np.float32)


def load_policy(checkpoint: Path, n_action_steps: int | None = None, num_steps: int | None = None) -> TrainedPolicy:
    from minivla.generate import TASK

    return TrainedPolicy(Path(checkpoint), task=TASK, n_action_steps=n_action_steps, num_steps=num_steps)


def preflight(checkpoint: Path, data: Path, run_id: str, runs_dir: Path | None = None) -> dict:
    """Everything that would make the record wrong, checked before the rollouts.

    Returns the training settings stored with the checkpoint, to go in the record.
    """
    from minivla.runs import RUNS_DIR

    record = Path(runs_dir or RUNS_DIR) / run_id / "run.json"
    if record.exists():
        raise FileExistsError(f"run {run_id!r} is already recorded at {record}; pick a new --run-id")
    if not (Path(data) / "meta" / "info.json").exists():
        raise FileNotFoundError(f"{data} is not a dataset (no meta/info.json)")
    train_config = Path(checkpoint) / "train_config.json"
    if not train_config.exists():
        return {}
    trained = json.loads(train_config.read_text())
    trained_on = (trained.get("dataset") or {}).get("root")
    # A checkpoint trained on another machine (Colab) names a path that is not here;
    # then only the dataset's folder name can be compared. If the path is here but is
    # another folder (a second clone on the same machine), the contents must be identical.
    if not trained_on:
        same = True
    elif not Path(trained_on).exists():
        same = Path(trained_on).name == Path(data).resolve().name
    elif Path(trained_on).resolve() == Path(data).resolve():
        same = True
    else:
        from minivla.runs import dataset_fingerprint

        same = Path(trained_on).name == Path(data).resolve().name and dataset_fingerprint(trained_on) == dataset_fingerprint(data)
    if not same:
        raise ValueError(f"the checkpoint was trained on {trained_on}, not {data}")
    # The checkpoint only remembers a path (usually a relative one), so in another clone the
    # path says nothing about the contents. Earlier records of this checkpoint do.
    from minivla.runs import dataset_fingerprint as fingerprint

    seen = set()
    for other in Path(runs_dir or RUNS_DIR).glob("*/run.json"):
        earlier = json.loads(other.read_text())
        if (earlier.get("config") or {}).get("checkpoint") == str(checkpoint) and earlier.get("dataset_fingerprint"):
            seen.add(earlier["dataset_fingerprint"])
    if seen and fingerprint(data) not in seen:
        raise ValueError(f"{data} is not the data that earlier runs of this checkpoint recorded (fingerprint {fingerprint(data)}, earlier runs {', '.join(sorted(seen))})")
    settings = {key: trained.get(key) for key in ("steps", "batch_size", "seed")}
    # "steps" is the planned total; the checkpoint itself may be an earlier save.
    step_file = Path(checkpoint).resolve().parent / "training_state" / "training_step.json"
    settings["checkpoint_step"] = json.loads(step_file.read_text()).get("step") if step_file.exists() else None
    return settings


def main(argv: list[str] | None = None) -> None:
    from minivla.runs import record_run

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="the dataset the checkpoint was trained on (checked against the checkpoint, then recorded)")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=EVAL_SEED_FLOOR)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--cube-range", type=float, default=1.0)
    parser.add_argument("--n-action-steps", type=int, default=None, help="how many steps of each predicted chunk to run before predicting again")
    parser.add_argument("--num-steps", type=int, default=None, help="SmolVLA only: denoising steps per chunk (the checkpoint's own value if left out)")
    parser.add_argument("--videos", type=int, default=0, help="also save videos of the first N episodes")
    args = parser.parse_args(argv)
    if args.seed < EVAL_SEED_FLOOR:
        parser.error(f"--seed must be at least {EVAL_SEED_FLOOR} so evaluation never reuses a training scene")
    try:
        training = preflight(args.checkpoint, args.data, args.run_id)
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    try:
        policy = load_policy(args.checkpoint, args.n_action_steps, args.num_steps)
    except ValueError as error:
        parser.error(str(error))
    timed = Timed(policy, policy.inference["n_action_steps"])
    if args.videos:
        evaluate(timed, args.videos, args.seed, MAX_STEPS, args.cube_range, video_dir=Path("outputs") / args.run_id / "eval_videos")
        timed.clear()  # the video rollouts are not part of the count
    result = evaluate(timed, args.n, args.seed, MAX_STEPS, args.cube_range)
    config = {
        "checkpoint": str(args.checkpoint), "n": args.n, "seed": args.seed, "cube_range": args.cube_range,
        "n_action_steps": args.n_action_steps, "policy_type": policy.kind, "policy_seeded": True,
        "inference": policy.inference,
        "purpose": "select" if args.seed >= SELECTION_SEED_FLOOR else "final",
        "training": training,
    }
    outcome = {**asdict(result), "timing": timing_summary(timed.chunk_seconds, timed.n_action_steps)}
    path = record_run(args.run_id, "eval", config, args.data, outcome)
    print(json.dumps(outcome, indent=2))
    print(f"recorded {path}")


if __name__ == "__main__":
    main()
