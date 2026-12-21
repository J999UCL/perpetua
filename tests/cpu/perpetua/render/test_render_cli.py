from perpetua.pipelines.shared.render.cli import _tracking_telemetry


def test_progress_reporter_exclusively_owns_integrated_tracking_telemetry() -> None:
    telemetry = object()

    assert _tracking_telemetry(telemetry, reporter=object()) is None
    assert _tracking_telemetry(telemetry, reporter=None) is telemetry
