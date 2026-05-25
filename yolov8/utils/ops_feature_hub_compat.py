#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility facade for GUI-facing ops feature hub helpers."""
from __future__ import annotations

import base64
import csv
import hashlib
import ast
import hmac
import io
import json
import math
import re
import secrets
import shutil
import sqlite3
import time
import tokenize
import zipfile
from dataclasses import asdict
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from typing import Any

import yaml

from yolov8.utils.model_artifacts import (
    ModelValidationRecord,
    UnifiedModelRecord,
    list_unified_models,
    normalize_model_task_type,
    rank_model_validation_records,
    record_model_validation_result,
    resolve_project_path,
    to_unified_relative_path,
)
from yolov8.utils.ops_feature_hub_constants import *  # noqa: F403
from yolov8.utils.ops_feature_hub_records import *  # noqa: F403
from yolov8.utils.ops_feature_hub_compat_core import *  # noqa: F403
from yolov8.utils.ops_feature_hub_compat_helpers import *  # noqa: F403
from yolov8.utils.ops_feature_hub_compat_delegates import *  # noqa: F403
from yolov8.utils.ops_feature_hub_compat_asset import *  # noqa: F403
from yolov8.utils.ops_feature_hub_compat_exports import COMPAT_EXPORTS
from yolov8.utils.ops_multi_site_effect import (
    build_multi_site_effect_comparison_report,
    list_multi_site_effect_comparison_reports,
)
from yolov8.utils.ops_dataset_augmentation import (
    DatasetAugmentationPresetComparison,
    DatasetAugmentationPresetRecord,
    compare_dataset_augmentation_preset,
    list_dataset_augmentation_presets,
    save_dataset_augmentation_preset,
)
from yolov8.utils.ops_inbox import (
    bulk_update_ops_inbox_messages,
    convert_ops_inbox_message_to_ticket,
    list_ops_inbox_messages,
    merge_duplicate_ops_inbox_messages,
    remind_ops_inbox_messages,
    sync_ops_message_inbox,
    update_ops_inbox_message,
)
from yolov8.utils.ops_release_review import (
    build_model_release_effect_review_v2,
    list_model_release_effect_review_v2_reports,
)


generate_ops_storage_capacity_forecast = generate_ops_capacity_forecast

__all__ = list(COMPAT_EXPORTS)
