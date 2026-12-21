from __future__ import annotations

from pathlib import Path

from perpetua.pipelines.shared.render.video import encode_mpeg4


class _FakeProcess:
    def __init__(self, command: list[str]) -> None:
        self.stdout = iter(
            (
                "frame=1\n",
                "progress=continue\n",
                "frame=2\n",
                "progress=end\n",
            )
        )
        Path(command[-1]).write_bytes(b"video")
        self.returncode = 0

    def wait(self) -> int:
        return self.returncode


def test_encode_mpeg4_reports_frame_progress(
    monkeypatch,
    tmp_path: Path,
) -> None:
    frames = tmp_path / "frames"
    frames.mkdir()
    for frame in (1, 2):
        (frames / f"{frame:04d}.jpg").write_bytes(b"jpeg")
    progress: list[tuple[str, int, int]] = []

    monkeypatch.setattr(
        "perpetua.pipelines.shared.render.video.subprocess.Popen",
        lambda command, **_kwargs: _FakeProcess(command),
    )

    result = encode_mpeg4(
        ffmpeg_path=Path("/usr/bin/ffmpeg"),
        directory=frames,
        camera_name="Camera_View0",
        start_frame=1,
        frame_count=2,
        fps=30,
        quality=5,
        progress_callback=lambda camera, completed, total: progress.append(
            (camera, completed, total)
        ),
    )

    assert result == frames / "video.mp4"
    assert result.read_bytes() == b"video"
    assert progress == [
        ("Camera_View0", 0, 2),
        ("Camera_View0", 1, 2),
        ("Camera_View0", 2, 2),
    ]
