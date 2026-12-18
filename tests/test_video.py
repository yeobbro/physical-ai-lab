from pathlib import Path

import imageio
import numpy as np
import pytest
import yaml

from minivla.video import DEFAULT_FONT, FPS, HEIGHT, WIDTH, build, card, load_storyboard, panel, storyboard_seconds

REPO = Path(__file__).resolve().parents[1]
needs_font = pytest.mark.skipif(not Path(DEFAULT_FONT).exists(), reason="the default Korean font is a macOS system font")


def solid(colour, count, height=24, width=32):
    return [np.full((height, width, 3), colour, dtype=np.uint8) for _ in range(count)]


def write_clip(path, frames):
    imageio.mimsave(path, frames, fps=FPS, macro_block_size=1)
    return path


@needs_font
def test_card_has_the_right_size_and_length():
    frames = card(["제목", "둘째 줄"], 2.0)
    assert len(frames) == 60
    assert all(f.shape == (HEIGHT, WIDTH, 3) and f.dtype == np.uint8 for f in frames)
    assert len(np.unique(frames[0].reshape(-1, 3), axis=0)) > 1


@needs_font
def test_panel_shorter_clip_holds_its_last_frame():
    short = solid(0, 9) + solid(255, 1)  # ends on white; looping on its own would show black at frame 20
    long = solid(0, 29) + solid((255, 0, 0), 1)
    frames = panel([short, long], ["짧은 쪽", "긴 쪽"], "", 1.0)
    assert tuple(frames[5][HEIGHT // 2 - 60, WIDTH // 4]) == (0, 0, 0)
    assert tuple(frames[20][HEIGHT // 2 - 60, WIDTH // 4]) == (255, 255, 255)


@needs_font
def test_panel_caption_changes_the_caption_band():
    clip = solid(128, 5)
    without = panel([clip], ["a"], "", 0.2)[0]
    with_caption = panel([clip], ["a"], "자막이 여기에 들어간다", 0.2)[0]
    band = slice(HEIGHT - 120, HEIGHT)
    assert not np.array_equal(without[band], with_caption[band])
    assert np.array_equal(without[: HEIGHT // 2], with_caption[: HEIGHT // 2])


@needs_font
def test_panel_fills_the_requested_seconds_by_looping():
    frames = panel([solid(0, 9) + solid(255, 1)], ["a"], "", 3.0)
    assert len(frames) == 90
    centre = [int(f[HEIGHT // 2 - 60, WIDTH // 2, 0]) for f in frames]
    # 10 frames of clip, then the last frame held for a second, then from the start again
    assert centre[9] == 255 and centre[39] == 255 and centre[40] == 0


def test_load_storyboard_names_every_missing_source(tmp_path):
    board = tmp_path / "board.yaml"
    board.write_text(yaml.safe_dump({"scenes": [
        {"kind": "clips", "seconds": 1, "sources": [str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4")], "labels": ["a", "b"], "caption": ""},
    ]}))
    with pytest.raises(FileNotFoundError) as error:
        load_storyboard(board)
    assert "a.mp4" in str(error.value) and "b.mp4" in str(error.value)


@needs_font
def test_build_refuses_to_overwrite(tmp_path):
    out = tmp_path / "out.mp4"
    out.write_bytes(b"x")
    with pytest.raises(FileExistsError):
        build([{"kind": "card", "seconds": 1, "lines": ["a"]}], out)
    assert out.read_bytes() == b"x"


@needs_font
def test_build_writes_a_video_of_the_planned_length(tmp_path):
    clip = write_clip(tmp_path / "clip.mp4", solid(200, 12, 240, 320))
    board = tmp_path / "board.yaml"
    board.write_text(yaml.safe_dump({"scenes": [
        {"kind": "card", "seconds": 1, "lines": ["제목"]},
        {"kind": "clips", "seconds": 1, "sources": [str(clip)], "labels": ["a"], "caption": "자막"},
    ]}, allow_unicode=True))
    scenes = load_storyboard(board)
    out = tmp_path / "out" / "demo.mp4"
    assert build(scenes, out) == pytest.approx(2.0)
    frames = imageio.mimread(out, memtest=False)
    assert abs(len(frames) - 60) <= 1 and frames[0].shape == (HEIGHT, WIDTH, 3)


def test_demo_storyboard_claims_are_recorded_and_length_is_in_range():
    from minivla.runs import unrecorded_claims

    scenes = yaml.safe_load((REPO / "configs" / "demo_video.yaml").read_text())["scenes"]
    words = "\n".join(text for s in scenes for text in [s.get("caption", ""), *s.get("lines", []), *s.get("labels", [])])
    assert unrecorded_claims(words, REPO / "runs") == []
    assert 120 <= storyboard_seconds(scenes) <= 180


def _board(tmp_path, scenes):
    board = tmp_path / "board.yaml"
    board.write_text(yaml.safe_dump({"scenes": scenes}, allow_unicode=True))
    return board


def _dataset_with(tmp_path, episodes):
    (tmp_path / "data" / "meta").mkdir(parents=True)
    (tmp_path / "data" / "meta" / "info.json").write_text('{"total_episodes": %d}' % episodes)
    return str(tmp_path / "data")


def test_load_storyboard_rejects_an_episode_the_dataset_does_not_have(tmp_path):
    scene = {"kind": "episodes", "seconds": 1, "data": _dataset_with(tmp_path, 3), "episodes": [0, 999], "labels": ["a", "b"], "caption": ""}
    with pytest.raises(ValueError, match="999"):
        load_storyboard(_board(tmp_path, [scene]))


def test_load_storyboard_rejects_labels_that_do_not_match_the_clips(tmp_path):
    scene = {"kind": "episodes", "seconds": 1, "data": _dataset_with(tmp_path, 3), "episodes": [0, 1], "labels": ["only one"], "caption": ""}
    with pytest.raises(ValueError, match="label"):
        load_storyboard(_board(tmp_path, [scene]))


def test_load_storyboard_rejects_more_than_four_clips(tmp_path):
    scene = {"kind": "episodes", "seconds": 1, "data": _dataset_with(tmp_path, 9), "episodes": [0, 1, 2, 3, 4], "labels": list("abcde"), "caption": ""}
    with pytest.raises(ValueError, match="1 to 4"):
        load_storyboard(_board(tmp_path, [scene]))


@needs_font
def test_build_that_fails_part_way_leaves_no_video_behind(tmp_path):
    out = tmp_path / "out.mp4"
    scenes = [{"kind": "card", "seconds": 1, "lines": ["a"]}, {"kind": "clips", "seconds": 1, "sources": [str(tmp_path / "gone.mp4")], "labels": ["a"], "caption": ""}]
    with pytest.raises(Exception):
        build(scenes, out)
    assert list(tmp_path.iterdir()) == []
