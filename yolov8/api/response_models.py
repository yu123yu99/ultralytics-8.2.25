#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pydantic response models for the local API server."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ApiSuccessResponse(BaseModel):
    success: bool = True


class ApiErrorDetail(BaseModel):
    code: str
    message: str
    details: Optional[Any] = None


class ApiErrorResponse(BaseModel):
    success: bool = False
    error: ApiErrorDetail
    path: Optional[str] = None
    timestamp: str


class RootResponse(BaseModel):
    message: str
    version: str
    status: str
    endpoints: Dict[str, str]


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    cached_models: List[str] = Field(default_factory=list)
    backend_statuses: List[Dict[str, Any]] = Field(default_factory=list)
    inference_degraded: bool = False
    auth_enabled: bool
    rate_limit_enabled: bool
    gpu_available: bool
    vram_free_gb: float


class InferenceBackendMetricsResponse(ApiSuccessResponse):
    timestamp: str
    summary: Dict[str, Any]
    engines: List[Dict[str, Any]] = Field(default_factory=list)


class ModelArtifactInfo(BaseModel):
    path: str
    size_mb: float
    cached: bool


class ModelsListResponse(ApiSuccessResponse):
    models: Dict[str, ModelArtifactInfo]


class MessageResponse(ApiSuccessResponse):
    message: str


class ModelUploadResponse(MessageResponse):
    model_path: str


class TrainingStatusResponse(ApiSuccessResponse):
    statistics: Dict[str, Any]


class SystemStatusResponse(ApiSuccessResponse):
    cpu_percent: float
    memory_percent: float
    disk_percent: float
    gpu: Dict[str, Any]


class ExportResultsResponse(ApiSuccessResponse):
    output_path: Optional[str] = None


class AuthStatisticsResponse(ApiSuccessResponse):
    statistics: Dict[str, Any]


class ApiKeyCreateResponse(ApiSuccessResponse):
    key_id: str
    api_key: str
    permissions: List[str]
    expires_in: Optional[int] = None
    message: str


class BatchDetectionResponse(ApiSuccessResponse):
    total: int
    results: List[Dict[str, Any]]


class VideoDetectionResponse(ApiSuccessResponse):
    message: str
    results_path: Optional[str] = None


class AlertHistoryResponse(ApiSuccessResponse):
    count: int
    alerts: List[Dict[str, Any]]


class StreamStatusResponse(ApiSuccessResponse):
    streams: List[Any] = Field(default_factory=list)
    note: Optional[str] = None
