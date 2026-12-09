"""Image, video, and atomic JSON helpers for RoboCasa-GR1 closed-loop evaluation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

IMAGE_HEIGHT = 256
IMAGE_WIDTH = 320
ENCODING_PARAMS = [
    "-crf", "10", "-preset", "fast", "-threads", "2",
    "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709",
    "-colorspace", "bt709", "-color_primaries", "bt709",
    "-color_trc", "bt709", "-color_range", "tv",
]


def process_rgb_model(raw):
    """Resize native 800x1280 egoview RGB to 256x320 using center horizontal crop."""
    import cv2

    if raw.shape != (800, 1280, 3):
        raise ValueError(f"Expected native 800x1280 RGB image, got {raw.shape}")
    return cv2.resize(raw, (384, 256), interpolation=cv2.INTER_LINEAR)[:, 32:352].copy()


def atomic_write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, destination)


class CleanVideoWriter:
    """Atomic H.264 video writer matching the 256x320@20fps GR1 evaluation contract."""

    def __init__(self, destination: str | Path, crf: int = 10) -> None:
        import imageio.v2 as imageio

        self.destination = Path(destination)
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        self.temporary = self.destination.with_name(
            f".{self.destination.stem}.{os.getpid()}.tmp.mp4"
        )
        params = ENCODING_PARAMS.copy()
        params[1] = str(crf)
        self.writer = imageio.get_writer(
            self.temporary,
            fps=20,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=None,
            output_params=params,
        )

    def append(self, rgb) -> None:
        if rgb.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
            raise ValueError(f"Expected RGB frame ({IMAGE_HEIGHT}, {IMAGE_WIDTH}, 3), got {rgb.shape}")
        self.writer.append_data(rgb)

    def close(self, *, publish: bool) -> None:
        self.writer.close()
        if publish:
            self.temporary.replace(self.destination)
        elif self.temporary.exists():
            self.temporary.unlink()
