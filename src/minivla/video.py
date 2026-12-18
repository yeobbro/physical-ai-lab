"""Put recorded clips side by side with Korean captions and write one demo video.

    python -m minivla.video --storyboard configs/demo_video.yaml --out outputs/demo/mini-vla-loop.mp4

The storyboard is a YAML file with a list of scenes:

    scenes:
      - {kind: card, seconds: 6, lines: [제목, 둘째 줄]}
      - {kind: clips, seconds: 20, sources: [a.mp4, b.mp4], labels: [왼쪽, 오른쪽], caption: 자막}
      - {kind: episodes, seconds: 14, data: data/clean_v1, episodes: [0, 1, 2], labels: [...], caption: 자막}
      - {kind: image, seconds: 14, source: docs/stages/img/quality-review.jpg, caption: 자막}

No sound. Text is drawn with Pillow because not every ffmpeg build can draw text.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import imageio
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

WIDTH = 1280
HEIGHT = 720
FPS = 30
DEFAULT_FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"

MIN_SECONDS, MAX_SECONDS = 120, 180
_BACKGROUND = (18, 20, 24)
_TEXT = (236, 236, 236)
_DIM = (170, 176, 186)
_CAPTION_BAND = 120  # pixels at the bottom kept for the caption
_LABEL_BAND = 40  # pixels under each clip kept for its label
_HOLD = FPS  # a clip rests on its last frame this long before starting over


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    if not Path(path).exists():
        raise FileNotFoundError(f"font {path} is not on this machine; pass another one with --font")
    return ImageFont.truetype(path, size)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    lines, current = [], ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if current and draw.textlength(trial, font=font) > max_width:
            lines.append(current)
            current = word
        else:
            current = trial
    return lines + [current] if current else lines


def _centred(draw: ImageDraw.ImageDraw, text: str, font, centre_x: float, y: float, fill) -> None:
    draw.text((centre_x - draw.textlength(text, font=font) / 2, y), text, font=font, fill=fill)


def card(lines: list[str], seconds: float, font: str = DEFAULT_FONT) -> list[np.ndarray]:
    """A text-only scene: the first line large, the rest smaller, centred."""
    image = Image.new("RGB", (WIDTH, HEIGHT), _BACKGROUND)
    draw = ImageDraw.Draw(image)
    title, body = _font(font, 56), _font(font, 32)
    wrapped = [(text, title if i == 0 else body) for i, line in enumerate(lines) for text in _wrap(draw, line, title if i == 0 else body, WIDTH - 160)]
    heights = [84 if f is title else 52 for _, f in wrapped]
    y = (HEIGHT - sum(heights)) / 2
    for (text, f), height in zip(wrapped, heights):
        _centred(draw, text, f, WIDTH / 2, y, _TEXT if f is title else _DIM)
        y += height
    frame = np.asarray(image, dtype=np.uint8)
    return [frame] * round(seconds * FPS)


def _cells(count: int) -> list[tuple[int, int, int, int]]:
    """(x, y, width, height) of each clip's cell, label band included."""
    area = HEIGHT - _CAPTION_BAND
    if count == 4:
        return [(x * WIDTH // 2, y * area // 2, WIDTH // 2, area // 2) for y in range(2) for x in range(2)]
    return [(i * WIDTH // count, 0, WIDTH // count, area) for i in range(count)]


def _fit(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    scale = min(width / frame.shape[1], height / frame.shape[0])
    whole = int(scale)
    if whole >= 1 and scale - whole < 0.25:  # close to a whole multiple: keep the pixels crisp
        return np.repeat(np.repeat(frame, whole, axis=0), whole, axis=1)
    size = (max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale)))
    return np.asarray(Image.fromarray(frame).resize(size, Image.BICUBIC), dtype=np.uint8)


def _panel_frames(sources: list[list[np.ndarray]], labels: list[str], caption: str, seconds: float, font: str) -> Iterator[np.ndarray]:
    if not 1 <= len(sources) <= 4:
        raise ValueError("a panel shows 1 to 4 clips")
    if len(labels) != len(sources):
        raise ValueError("a panel needs one label per clip")
    if any(len(clip) == 0 for clip in sources):
        raise ValueError("a clip has no frames")
    image = Image.new("RGB", (WIDTH, HEIGHT), _BACKGROUND)
    draw = ImageDraw.Draw(image)
    label_font, caption_font = _font(font, 26), _font(font, 30)
    placed = []
    for clip, label, (x, y, width, height) in zip(sources, labels, _cells(len(sources))):
        fitted = [_fit(frame, width - 16, height - _LABEL_BAND - 16) for frame in clip]
        h, w = fitted[0].shape[:2]
        left, top = x + (width - w) // 2, y + (height - _LABEL_BAND - h) // 2
        placed.append((fitted, left, top))
        _centred(draw, label, label_font, x + width / 2, top + h + 6, _DIM)
    lines = _wrap(draw, caption, caption_font, WIDTH - 80)
    y = HEIGHT - _CAPTION_BAND + (_CAPTION_BAND - 40 * len(lines)) / 2
    for line in lines:
        _centred(draw, line, caption_font, WIDTH / 2, y, _TEXT)
        y += 40
    base = np.asarray(image, dtype=np.uint8)
    cycle = max(len(clip) for clip in sources) + _HOLD
    for t in range(round(seconds * FPS)):
        frame = base.copy()
        for fitted, left, top in placed:
            shown = fitted[min(t % cycle, len(fitted) - 1)]
            frame[top : top + shown.shape[0], left : left + shown.shape[1]] = shown
        yield frame


def panel(sources: list[list[np.ndarray]], labels: list[str], caption: str, seconds: float, font: str = DEFAULT_FONT) -> list[np.ndarray]:
    """1 to 4 clips side by side (4 as a 2x2 grid), a label under each and a caption below.

    Clips loop together: every clip rests on its last frame until the longest one has
    ended and a further second has passed, then all start again.
    """
    return list(_panel_frames(sources, labels, caption, seconds, font))


def read_clip(path: Path) -> list[np.ndarray]:
    return [np.asarray(frame, dtype=np.uint8)[..., :3] for frame in imageio.mimread(path, memtest=False)]


def read_image(path: Path) -> list[np.ndarray]:
    return [np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)]


def episode_clip(data_root: Path, episode: int) -> list[np.ndarray]:
    return _episode_clips(data_root, [episode])[0]


def _episode_clips(data_root: Path, episodes: list[int]) -> list[list[np.ndarray]]:
    from minivla.dataset_io import episode_bounds, load_episode, open_dataset

    dataset = open_dataset(Path(data_root))
    bounds = episode_bounds(dataset)
    return [list(load_episode(dataset, *bounds[index]).images) for index in episodes]


def load_storyboard(path: Path) -> list[dict]:
    """Read the scenes and make sure everything they point at exists, before any frame is written."""
    scenes = yaml.safe_load(Path(path).read_text())["scenes"]
    missing = []
    for number, scene in enumerate(scenes, start=1):
        kind = scene.get("kind")
        if kind == "card":
            continue
        if kind == "clips":
            needed, count = [Path(p) for p in scene["sources"]], len(scene["sources"])
        elif kind == "image":
            needed, count = [Path(scene["source"])], 1
        elif kind == "episodes":
            info = Path(scene["data"]) / "meta" / "info.json"
            needed, count = [info], len(scene["episodes"])
            if info.exists():
                total = json.loads(info.read_text())["total_episodes"]
                absent = [e for e in scene["episodes"] if not 0 <= e < total]
                if absent:
                    raise ValueError(f"scene {number}: {scene['data']} has episodes 0 to {total - 1}, not {absent}")
        else:
            raise ValueError(f"scene {number}: unknown scene kind {kind!r}")
        if not 1 <= count <= 4:
            raise ValueError(f"scene {number}: a scene shows 1 to 4 clips, not {count}")
        if scene.get("labels") and len(scene["labels"]) != count:
            raise ValueError(f"scene {number}: {len(scene['labels'])} labels for {count} clips")
        missing += [str(p) for p in needed if not p.exists()]
    if missing:
        raise FileNotFoundError("the storyboard points at files that are not here: " + ", ".join(missing))
    return scenes


def storyboard_seconds(storyboard: list[dict]) -> float:
    return float(sum(scene["seconds"] for scene in storyboard))


def _scene_frames(scene: dict, font: str) -> Iterator[np.ndarray]:
    if scene["kind"] == "card":
        return iter(card(scene["lines"], scene["seconds"], font))
    if scene["kind"] == "clips":
        sources = [read_clip(Path(p)) for p in scene["sources"]]
    elif scene["kind"] == "episodes":
        sources = _episode_clips(Path(scene["data"]), scene["episodes"])
    else:
        sources = [read_image(Path(scene["source"]))]
    labels = scene.get("labels") or [""] * len(sources)
    return _panel_frames(sources, labels, scene.get("caption", ""), scene["seconds"], font)


def build(storyboard: list[dict], out: Path, font: str = DEFAULT_FONT) -> float:
    """Write the video scene by scene and return its length in seconds."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} already exists; delete it or pick another --out")
    _font(font, 30)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    partial = out.with_name(out.stem + ".partial" + out.suffix)  # only a finished video gets the real name
    try:
        with imageio.get_writer(partial, fps=FPS, quality=8, macro_block_size=1) as writer:
            for scene in storyboard:
                for frame in _scene_frames(scene, font):
                    writer.append_data(frame)
                    count += 1
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.rename(out)
    return count / FPS


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--storyboard", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--font", default=DEFAULT_FONT, help="a font file that has Korean glyphs")
    args = parser.parse_args(argv)
    try:
        scenes = load_storyboard(args.storyboard)
        planned = storyboard_seconds(scenes)
        if not MIN_SECONDS <= planned <= MAX_SECONDS:
            parser.error(f"the storyboard adds up to {planned:.0f} s; the demo should be {MIN_SECONDS} to {MAX_SECONDS} s")
        seconds = build(scenes, args.out, args.font)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.error(str(error))
    print(f"wrote {args.out} ({seconds:.0f} s, {WIDTH}x{HEIGHT}, {FPS} fps)")


if __name__ == "__main__":
    main()
