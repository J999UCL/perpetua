"""MPEG-4 encoding for complete RGB frame sequences."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path

VideoProgressCallback = Callable[[str, int, int], None]


def encode_mpeg4(
    *,
    ffmpeg_path: Path | str,
    directory: Path,
    camera_name: str,
    start_frame: int,
    frame_count: int,
    fps: int,
    quality: int,
    progress_callback: VideoProgressCallback | None = None,
) -> Path:
    output = directory / "video.mp4"
    temporary = directory / ".video.tmp.mp4"
    temporary.unlink(missing_ok=True)
    command = [
        str(ffmpeg_path),
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-start_number",
        str(start_frame),
        "-i",
        str(directory / "%04d.jpg"),
        "-frames:v",
        str(frame_count),
        "-c:v",
        "mpeg4",
        "-q:v",
        str(quality),
        "-pix_fmt",
        "yuv420p",
        "-progress",
        "pipe:1",
        "-nostats",
        str(temporary),
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    if process.stdout is None:
        raise RuntimeError("ffmpeg did not expose its progress stream")
    last_frame = 0
    messages = []
    if progress_callback is not None:
        progress_callback(camera_name, 0, frame_count)
    for line in process.stdout:
        messages.append(line)
        if not line.startswith("frame="):
            continue
        completed = min(frame_count, max(0, int(line.split("=", 1)[1])))
        if completed > last_frame and progress_callback is not None:
            progress_callback(camera_name, completed, frame_count)
        last_frame = max(last_frame, completed)
    returncode = process.wait()
    if returncode != 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg failed for {camera_name} with exit code {returncode}:\n"
            + "".join(messages)
        )
    if not temporary.is_file() or temporary.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg did not produce {temporary}")
    os.replace(temporary, output)
    if last_frame < frame_count and progress_callback is not None:
        progress_callback(camera_name, frame_count, frame_count)
    return output


__all__ = ["VideoProgressCallback", "encode_mpeg4"]
