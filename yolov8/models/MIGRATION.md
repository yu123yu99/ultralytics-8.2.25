# YOLOv8 Models Migration Guide

## Overview

The YOLOv8 models package is transitioning from a monolithic structure to a modular architecture.

## Architecture Changes

### Old Structure (Deprecated)
```python
# yolo.py (2,295 lines) - DEPRECATED, now yolo_legacy.py
- Contains all YOLO versions in one file
- Conditional imports based on yolo_name
- Imports from yolocode for backward compatibility
```

### New Structure (Recommended)
```python
# Modular structure
yolov8/models/
├── yolov8/          # YOLOv8 specific models (NEW)
│   ├── base.py
│   ├── detect.py
│   ├── segment.py
│   ├── pose.py
│   └── ...
├── yolov5/          # YOLOv5 models
├── yolov7/          # YOLOv7 models
├── yolov9/          # YOLOv9 models
└── tasks.py         # Unified interface
```

## Migration Examples

### Before (Old Way)
```python
# Direct import from yolo.py (now deprecated)
from yolov8.models.yolo import DetectionModel_YOLOV5
```

### After (New Way)
```python
# Option 1: Use unified interface (recommended)
from yolov8.models import DetectionModel

# Option 2: Use version-specific module
from yolov8.models.yolov8 import DetectionModel as YOLOv8DetectionModel
```

## Deprecation Timeline

- **Current**: yolo_legacy.py available with deprecation warnings
- **3 months**: Migration guide and examples provided
- **6 months**: yolo_legacy.py marked for removal
- **12 months**: yolo_legacy.py removed

## Benefits of New Architecture

1. **Modularity**: Each YOLO version in its own directory
2. **Maintainability**: Smaller, focused files
3. **Clarity**: Clear separation of concerns
4. **Performance**: Faster imports (no conditional logic)

## Need Help?

- Check `models/__init__.py` for available imports
- See `models/yolov8/` for YOLOv8 specific implementations
- Refer to `models/tasks.py` for unified model interface

## Status

✅ New modular structure implemented
⚠️ yolo_legacy.py deprecated (backward compatibility maintained)
📝 Migration in progress
