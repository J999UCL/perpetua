from tools import test as test_runner


def test_cpu_gpu_profile_runs_cpu_before_runtime_preflight(monkeypatch) -> None:
    events = []

    def run_pytest(name, path):
        events.append(("pytest", name, path))
        return test_runner.Result(name=name, status="PASS")

    def run_command(name, command):
        events.append(("preflight", name, tuple(command)))
        return test_runner.Result(name=name, status="PASS")

    monkeypatch.setattr(test_runner, "PREFLIGHTS", (("CUDA", "pass"),))
    monkeypatch.setattr(test_runner, "run_pytest", run_pytest)
    monkeypatch.setattr(test_runner, "run_command", run_command)
    monkeypatch.setattr(test_runner, "print_summary", lambda _results: None)

    assert test_runner.run_profile("cpu-gpu") == 0
    assert events == [
        ("pytest", "cpu", "tests/cpu"),
        ("preflight", "preflight: CUDA", (test_runner.sys.executable, "-c", "pass")),
        ("pytest", "native", "tests/native"),
        ("pytest", "gpu", "tests/gpu"),
    ]


def test_cpu_failure_stops_before_native_and_gpu_work(monkeypatch) -> None:
    events = []

    def run_pytest(name, path):
        events.append(("pytest", name, path))
        return test_runner.Result(name=name, status="FAIL")

    monkeypatch.setattr(test_runner, "run_pytest", run_pytest)
    monkeypatch.setattr(
        test_runner,
        "run_command",
        lambda *_args, **_kwargs: events.append(("unexpected",)),
    )
    monkeypatch.setattr(test_runner, "print_summary", lambda _results: None)

    assert test_runner.run_profile("cpu-gpu") == 1
    assert events == [("pytest", "cpu", "tests/cpu")]


def test_failed_runtime_preflight_stops_native_and_gpu_tests(monkeypatch) -> None:
    events = []

    def run_pytest(name, path):
        events.append(("pytest", name, path))
        return test_runner.Result(name=name, status="PASS")

    def run_command(name, command):
        events.append(("preflight", name, tuple(command)))
        return test_runner.Result(name=name, status="FAIL")

    monkeypatch.setattr(test_runner, "PREFLIGHTS", (("CUDA", "pass"),))
    monkeypatch.setattr(test_runner, "run_pytest", run_pytest)
    monkeypatch.setattr(test_runner, "run_command", run_command)
    monkeypatch.setattr(test_runner, "print_summary", lambda _results: None)

    assert test_runner.run_profile("cpu-gpu") == 1
    assert events == [
        ("pytest", "cpu", "tests/cpu"),
        ("preflight", "preflight: CUDA", (test_runner.sys.executable, "-c", "pass")),
    ]
