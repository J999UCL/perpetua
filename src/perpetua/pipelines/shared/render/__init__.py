"""Render saved Blender scenes into tracking-ready products."""

from __future__ import annotations


def __getattr__(name: str):
    if name in {"RenderConfig", "RenderResult", "render_saved_scene"}:
        from perpetua.pipelines.shared.render import pipeline

        return getattr(pipeline, name)
    raise AttributeError(name)

__all__ = ["RenderConfig", "RenderResult", "render_saved_scene"]
