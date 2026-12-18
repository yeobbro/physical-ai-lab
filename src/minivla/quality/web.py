"""A local web page for reviewing a checked dataset episode by episode.

    python -m minivla.quality.run --data data/raw_v1      # writes quality.jsonl
    python -m minivla.quality.web --data data/raw_v1      # http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import json
import threading
from dataclasses import asdict
from pathlib import Path

import imageio
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from minivla.dataset_io import episode_bounds, load_episode, open_dataset
from minivla.quality.run import OVERRIDES_FILE, QUALITY_FILE, read_reports

STATIC = Path(__file__).parent / "static"
VIDEO_CACHE = ".viewer_cache"


class Override(BaseModel):
    passed: bool | None


def create_app(data_root: Path) -> FastAPI:
    data_root = Path(data_root)
    if not (data_root / QUALITY_FILE).exists():
        raise FileNotFoundError(f"{data_root / QUALITY_FILE} not found; run `python -m minivla.quality.run --data {data_root}` first")
    reports = {report.episode_index: report for report in read_reports(data_root)}
    dataset = open_dataset(data_root)
    bounds = episode_bounds(dataset)
    overrides_path = data_root / OVERRIDES_FILE
    lock = threading.Lock()
    app = FastAPI(title="minivla quality review")

    def read_overrides() -> dict[str, bool]:
        return json.loads(overrides_path.read_text()) if overrides_path.exists() else {}

    def require(index: int):
        if index not in reports or not 0 <= index < len(bounds):
            raise HTTPException(status_code=404, detail=f"no episode {index}")
        return reports[index]

    def summary(index: int, overrides: dict[str, bool]) -> dict:
        report = reports[index]
        override = overrides.get(str(index))
        return {
            "episode_index": index,
            "passed": report.passed,
            "reasons": report.reasons,
            "overridden": override is not None,
            "final_passed": report.passed if override is None else override,
        }

    @app.get("/")
    def index_page():
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.get("/api/episodes")
    def list_episodes():
        overrides = read_overrides()
        return [summary(index, overrides) for index in sorted(reports)]

    @app.get("/api/episodes/{index}")
    def episode_detail(index: int):
        report = require(index)
        with lock:
            episode = load_episode(dataset, *bounds[index], with_images=False)
        return {
            **summary(index, read_overrides()),
            "fps": dataset.fps,
            "metrics": asdict(report)["metrics"],
            "series": {"state": episode.states.tolist(), "action": episode.actions.tolist()},
        }

    @app.get("/api/episodes/{index}/video")
    def episode_video(index: int):
        require(index)
        path = data_root / VIDEO_CACHE / f"episode_{index:05d}.mp4"
        with lock:
            if not path.exists():
                path.parent.mkdir(exist_ok=True)
                episode = load_episode(dataset, *bounds[index])
                # yuv420p so browsers can play it
                imageio.mimsave(path, list(episode.images), fps=dataset.fps, macro_block_size=1, pixelformat="yuv420p")
        return FileResponse(path, media_type="video/mp4")

    @app.post("/api/episodes/{index}/override")
    def set_override(index: int, body: Override):
        require(index)
        with lock:
            overrides = read_overrides()
            if body.passed is None:
                overrides.pop(str(index), None)
            else:
                overrides[str(index)] = body.passed
            overrides_path.write_text(json.dumps(overrides, indent=2))
        return summary(index, overrides)

    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    uvicorn.run(create_app(args.data), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
