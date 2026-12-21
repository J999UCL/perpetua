"""Temporal smoothing shared by the Adam trajectory planners.

Adam moves every parameter by about ``lr`` per iteration whatever the gradient, and a
densely parameterised trajectory holds one independent parameter per frame, so
neighbouring frames decorrelate and the optimiser injects roughly ``lr`` metres of
curvature every step. At 30 fps that is ``lr * 900`` in metres per second squared: a
learning rate of 0.01 puts a floor of 9 m/s^2 on a trajectory no matter what any
acceleration term is weighted, because the noise is the optimiser's step rather than
anything the gradient asked for.

Blurring inside the autograd graph removes the frequencies that carry the noise, from
the score and from the gradient alike. Both camera planners have always done this, which
is why they converge with the same optimiser and the same learning rate.
"""

from __future__ import annotations

from typing import Any

__all__ = ["temporal_blur"]


def temporal_blur(
    torch: Any,
    functional: Any,
    values: Any,
    *,
    fps: float,
    seconds: float,
) -> Any:
    """Gaussian-blur ``(batch, frames, channels)`` along its frame axis.

    ``seconds`` is the full width of the window; the kernel keeps a quarter of it as its
    standard deviation, so a one-second blur reaches fifteen frames either side and holds
    a standard deviation of seven and a half. Reflected padding keeps the ends of the
    trajectory in place rather than pulling them toward zero.
    """

    radius = min(max(1, int(round(0.5 * seconds * fps))), values.shape[1] - 1)
    sigma = max(1.0, 0.25 * seconds * fps)
    offsets = torch.arange(-radius, radius + 1, dtype=values.dtype, device=values.device)
    kernel = torch.exp(-0.5 * (offsets / sigma).square())
    kernel = kernel / kernel.sum()
    channels = values.shape[-1]
    padded = functional.pad(values.transpose(1, 2), (radius, radius), mode="reflect")
    blurred = functional.conv1d(
        padded,
        kernel.reshape(1, 1, -1).expand(channels, 1, -1),
        groups=channels,
    )
    return blurred.transpose(1, 2)
