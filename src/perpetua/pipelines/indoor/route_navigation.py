"""Navigation construction shared by Adam route planning and actor validation."""

from __future__ import annotations

from typing import Any

from perpetua.pipelines.indoor.actor.navigation import NavigationConfig
from perpetua.pipelines.indoor.actor.navigation_sampling import NavigationBuild
from perpetua.pipelines.shared.kimodo.envelope import AUDITED_SMPLX_ENVELOPE

from .config import RouteConfig


def build_indoor_navigation(
    adapter: Any,
    layout: Any,
    config: RouteConfig,
) -> NavigationBuild:
    """Build the navigation grid consumed by the Adam planner and actor audit."""

    del layout
    navigation_config = NavigationConfig(
        cell_size=config.navigation_cell_size,
        agent_radius=config.navigation_radius,
        minimum_headroom=AUDITED_SMPLX_ENVELOPE.maximum_grounded_body_height,
        clearance_weight=1.0,
    )
    return adapter.build_navigation(
        navigation_config,
        max_layers=config.maximum_navigation_layers,
    )
