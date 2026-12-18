import os

from minivla.cloud_sync import restore_from_drive, save_to_drive


def make_checkpoint(run, step, finished=True):
    ckpt = run / "checkpoints" / f"{step:06d}"
    (ckpt / "pretrained_model").mkdir(parents=True)
    (ckpt / "pretrained_model" / "model.safetensors").write_text(f"weights {step}")
    (ckpt / "training_state").mkdir()
    (ckpt / "training_state" / "training_step.json").write_text(str(step))
    if finished:
        last = run / "checkpoints" / "last"
        if last.is_symlink():
            last.unlink()
        os.symlink(ckpt.name, last)


def test_save_copies_finished_checkpoints_without_symlinks(tmp_path):
    run, drive = tmp_path / "run", tmp_path / "drive"
    make_checkpoint(run, 5000)
    assert save_to_drive(run, drive) == [5000]
    assert (drive / "checkpoints" / "005000" / "pretrained_model" / "model.safetensors").read_text() == "weights 5000"
    assert not any(p.is_symlink() for p in drive.rglob("*"))


def test_save_skips_a_checkpoint_that_is_still_being_written(tmp_path):
    run, drive = tmp_path / "run", tmp_path / "drive"
    make_checkpoint(run, 5000)
    make_checkpoint(run, 10000, finished=False)
    assert save_to_drive(run, drive) == [5000]


def test_save_keeps_resume_state_only_for_the_newest(tmp_path):
    run, drive = tmp_path / "run", tmp_path / "drive"
    make_checkpoint(run, 5000)
    save_to_drive(run, drive)
    make_checkpoint(run, 10000)
    assert save_to_drive(run, drive) == [10000]
    assert not (drive / "checkpoints" / "005000" / "training_state").exists()
    assert (drive / "checkpoints" / "005000" / "pretrained_model").exists()
    assert (drive / "checkpoints" / "010000" / "training_state").exists()


def test_restore_brings_back_the_newest_and_points_last_at_it(tmp_path):
    run, drive = tmp_path / "run", tmp_path / "drive"
    make_checkpoint(run, 5000)
    make_checkpoint(run, 10000)
    save_to_drive(run, drive)
    fresh = tmp_path / "fresh"
    assert restore_from_drive(drive, fresh) == 10000
    assert (fresh / "checkpoints" / "last" / "training_state" / "training_step.json").read_text() == "10000"


def test_restore_with_nothing_saved_returns_none(tmp_path):
    assert restore_from_drive(tmp_path / "drive", tmp_path / "fresh") is None


def test_restore_ignores_a_copy_that_was_cut_off(tmp_path):
    run, drive = tmp_path / "run", tmp_path / "drive"
    make_checkpoint(run, 5000)
    save_to_drive(run, drive)
    (drive / "checkpoints" / "005000" / "COMPLETE").unlink()
    assert restore_from_drive(drive, tmp_path / "fresh") is None
