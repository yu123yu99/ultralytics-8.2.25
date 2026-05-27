from yolov8.utils.system.error_service import (
    DiagnosticTool,
    EnhancedAutoRecovery,
    ErrorContext,
    RecoveryAction,
)


def test_error_service_compat_objects_are_stateful():
    context = ErrorContext(operation="save", component="gui", metadata={"path": "config.yaml"})
    assert context.operation == "save"
    assert context.metadata["path"] == "config.yaml"

    action = RecoveryAction(name="mark", handler=lambda ctx: f"handled:{ctx.operation}")
    assert action.run(context) == "handled:save"

    diagnostics = DiagnosticTool()
    issue = diagnostics.add_issue(
        "OpenVINO missing",
        severity="warning",
        detail="openvino is not installed",
        suggestion="install openvino>=2024.0.0",
    )

    assert issue.name == "OpenVINO missing"
    assert diagnostics.has_issues("warning") is True
    assert diagnostics.summary()["total"] == 1


def test_enhanced_auto_recovery_retries_and_runs_actions():
    calls = []
    actions = []

    def recover(ctx):
        actions.append((ctx.operation, ctx.retry_count))

    def flaky():
        calls.append("call")
        if len(calls) == 1:
            raise RuntimeError("temporary")
        return "ok"

    recovery = EnhancedAutoRecovery(
        max_retries=1,
        recovery_actions=[RecoveryAction(name="recover", handler=recover)],
    )

    result = recovery.handle_with_auto_recovery(flaky)

    assert result.success is True
    assert result.retry_count == 1
    assert result.result == "ok"
    assert actions == [("flaky", 1)]
