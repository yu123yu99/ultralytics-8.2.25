from types import SimpleNamespace

from yolov8.tests import run_tests_with_coverage as basic_runner
from yolov8.tests import run_tests_with_coverage_enhanced as enhanced_runner


def _result(returncode: int, *, stdout: str = "", stderr: str = ""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


def test_basic_coverage_runner_stops_when_report_generation_fails(monkeypatch, capsys):
    responses = iter((_result(0), _result(7)))
    commands: list[list[str]] = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return next(responses)

    monkeypatch.setattr(basic_runner, "_run_coverage", fake_run)

    assert basic_runner.run_tests_with_coverage() == 7
    assert len(commands) == 2
    assert "Coverage reports generated successfully" not in capsys.readouterr().out


def test_basic_coverage_runner_reports_success_only_after_all_stages(monkeypatch, capsys):
    responses = iter((_result(0), _result(0), _result(0)))
    monkeypatch.setattr(basic_runner, "_run_coverage", lambda *args, **kwargs: next(responses))

    assert basic_runner.run_tests_with_coverage() == 0
    assert "Coverage reports generated successfully" in capsys.readouterr().out


def test_enhanced_coverage_runner_propagates_artifact_failure(monkeypatch, capsys):
    responses = iter(
        (
            _result(0),
            _result(0, stdout="coverage report"),
            _result(2, stderr="html failed"),
            _result(3, stderr="module report failed"),
        )
    )
    monkeypatch.setattr(
        enhanced_runner,
        "_run_coverage",
        lambda *args, **kwargs: next(responses),
    )

    result = enhanced_runner.run_tests_with_coverage_enhanced(
        generate_html=True,
        generate_xml=False,
        generate_json=False,
    )

    output = capsys.readouterr().out
    assert result == 1
    assert "Failed to generate HTML coverage report" in output
    assert "Coverage analysis completed successfully" not in output


def test_enhanced_coverage_runner_propagates_test_failure(monkeypatch):
    monkeypatch.setattr(
        enhanced_runner,
        "_run_coverage",
        lambda *args, **kwargs: _result(9, stderr="tests failed"),
    )

    assert enhanced_runner.run_tests_with_coverage_enhanced() == 9
