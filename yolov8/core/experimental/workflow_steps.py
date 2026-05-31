#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lightweight wrappers around AutoWorkflow steps.

These functions expose individual workflow steps for CLI, GUI, and scripting
callers without changing the underlying AutoWorkflow implementation.
"""

from __future__ import annotations

from typing import Any, Optional

from yolov8.core.workflow import AutoWorkflow


def _resolve_workflow(workflow: Optional[AutoWorkflow] = None) -> Any:
    return workflow if workflow is not None else AutoWorkflow()


def _run_workflow_step(
    method_name: str,
    workflow: Optional[AutoWorkflow] = None,
    *args: Any,
    **kwargs: Any,
) -> bool:
    wf = _resolve_workflow(workflow)
    method = getattr(wf, method_name, None)
    if not callable(method):
        raise AttributeError(f"workflow missing callable step: {method_name}")
    return bool(method(*args, **kwargs))


def run_data_preparation(workflow: Optional[AutoWorkflow] = None) -> bool:
    """Run the data preparation step."""
    return _run_workflow_step("run_data_preparation", workflow)


def run_training(workflow: Optional[AutoWorkflow] = None) -> bool:
    """Run the training step."""
    return _run_workflow_step("run_training", workflow)


def run_optimization(workflow: Optional[AutoWorkflow] = None) -> bool:
    """Run the optimization step."""
    return _run_workflow_step("run_optimization", workflow)


def run_deployment(workflow: Optional[AutoWorkflow] = None) -> bool:
    """Run the deployment step."""
    return _run_workflow_step("run_deployment", workflow)


def run_full_workflow(
    resume: bool = False,
    workflow: Optional[AutoWorkflow] = None,
) -> bool:
    """Run the complete workflow."""
    return _run_workflow_step(
        "run_full_workflow",
        workflow,
        resume=resume,
    )


__all__ = [
    "run_data_preparation",
    "run_training",
    "run_optimization",
    "run_deployment",
    "run_full_workflow",
]
