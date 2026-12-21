"""Fixed, cost-aware Modal resources for indoor pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModalStageResource:
    cpu: float | tuple[float, float]
    memory_mib: int | tuple[int, int]
    gpu: str | None = None
    timeout_seconds: int = 4 * 60 * 60

    def function_options(self) -> dict[str, object]:
        options: dict[str, object] = {
            "cpu": self.cpu,
            "memory": self.memory_mib,
            "timeout": self.timeout_seconds,
            "retries": 0,
            "min_containers": 0,
        }
        if self.gpu is not None:
            options["gpu"] = self.gpu
        return options


MODAL_STAGE_RESOURCES = {
    "orchestrator": ModalStageResource(
        cpu=0.125,
        memory_mib=512,
        timeout_seconds=24 * 60 * 60,
    ),
    "assets": ModalStageResource(cpu=4.0, memory_mib=32 * 1024),
    "environment": ModalStageResource(cpu=(4.0, 8.0), memory_mib=(16 * 1024, 32 * 1024)),
    "route": ModalStageResource(
        cpu=(2.0, 4.0),
        memory_mib=(8 * 1024, 16 * 1024),
        gpu="T4",
    ),
    "actor": ModalStageResource(
        cpu=(4.0, 8.0),
        memory_mib=(16 * 1024, 32 * 1024),
        gpu="A10",
    ),
    "camera": ModalStageResource(
        cpu=(4.0, 8.0),
        memory_mib=(16 * 1024, 32 * 1024),
        gpu="T4",
    ),
    "package": ModalStageResource(cpu=(1.0, 2.0), memory_mib=(4 * 1024, 8 * 1024)),
    "render_track": ModalStageResource(
        cpu=(2.0, 4.0),
        memory_mib=(16 * 1024, 32 * 1024),
        gpu="A10",
    ),
    "tracking": ModalStageResource(cpu=4.0, memory_mib=16 * 1024, gpu="A10"),
    "tracking_prepare": ModalStageResource(cpu=4.0, memory_mib=16 * 1024),
    "tracking_audit": ModalStageResource(cpu=2.0, memory_mib=8 * 1024),
    "tracking_raycast": ModalStageResource(cpu=4.0, memory_mib=16 * 1024, gpu="T4"),
}


def stage_resource(stage: str) -> ModalStageResource:
    try:
        return MODAL_STAGE_RESOURCES[stage]
    except KeyError as error:
        raise ValueError(f"unsupported Modal stage: {stage!r}") from error


__all__ = ["MODAL_STAGE_RESOURCES", "ModalStageResource", "stage_resource"]
