"""Keep a training run's checkpoints on a second disk (Google Drive on Colab), so a
session that disconnects can carry on from the last saved checkpoint.

Standard library only: the Colab notebook embeds this file as-is.
"""
import os
import shutil
from pathlib import Path

DONE = "COMPLETE"  # written last; a checkpoint folder without it was cut off mid-copy


def _steps(checkpoints: Path) -> list[int]:
    if not checkpoints.is_dir():
        return []
    return sorted(int(p.name) for p in checkpoints.iterdir() if p.is_dir() and not p.is_symlink() and p.name.isdigit())


def save_to_drive(run_dir, drive_dir) -> list[int]:
    """Copy checkpoints the trainer has finished writing. Returns the steps copied now.

    Every checkpoint keeps its model; only the newest keeps the (large) state needed
    to resume. Nothing is copied as a symlink, which Drive cannot store.
    """
    source, target = Path(run_dir) / "checkpoints", Path(drive_dir) / "checkpoints"
    last = source / "last"
    if not last.is_symlink():
        return []
    newest_finished = int(os.readlink(last))
    copied = []
    for step in _steps(source):
        destination = target / f"{step:06d}"
        if step > newest_finished or (destination / DONE).exists():
            continue
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(source / f"{step:06d}", destination, symlinks=False)
        (destination / DONE).write_text("")
        copied.append(step)
    saved = [s for s in _steps(target) if (target / f"{s:06d}" / DONE).exists()]
    for step in saved[:-1]:
        shutil.rmtree(target / f"{step:06d}" / "training_state", ignore_errors=True)
    return copied


def restore_from_drive(drive_dir, run_dir):
    """Bring the newest resumable checkpoint back. Returns its step, or None."""
    source, target = Path(drive_dir) / "checkpoints", Path(run_dir) / "checkpoints"
    resumable = [
        s for s in _steps(source)
        if (source / f"{s:06d}" / DONE).exists() and (source / f"{s:06d}" / "training_state").is_dir()
    ]
    if not resumable:
        return None
    step = resumable[-1]
    name = f"{step:06d}"
    target.mkdir(parents=True, exist_ok=True)
    if not (target / name).exists():
        shutil.copytree(source / name, target / name, ignore=shutil.ignore_patterns(DONE))
    last = target / "last"
    if last.is_symlink() or last.exists():
        last.unlink()
    os.symlink(name, last)
    return step
