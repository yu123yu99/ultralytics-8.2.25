API Reference
=============

This section contains the API documentation for all modules.

.. toctree::
   :maxdepth: 2

   ../API_REFERENCE
   ../VLM_API_GUIDE

Commands Module
---------------

.. automodule:: yolov8.commands
   :members:
   :undoc-members:
   :show-inheritance:

Base Command
~~~~~~~~~~~~

.. autoclass:: yolov8.commands.base.BaseCommand
   :members:
   :special-members: __init__
   :undoc-members:

Train Command
~~~~~~~~~~~~~

.. autoclass:: yolov8.commands.train.TrainCommand
   :members:
   :special-members: __init__
   :undoc-members:

Predict Command
~~~~~~~~~~~~~~~

.. autoclass:: yolov8.commands.predict.PredictCommand
   :members:
   :special-members: __init__
   :undoc-members:

VLM Module
----------

.. automodule:: yolov8.vlm
   :members:
   :undoc-members:
   :show-inheritance:

VLM Manager
~~~~~~~~~~~

.. autoclass:: yolov8.vlm.vlm_manager.VLMManager
   :members:
   :special-members: __init__
   :undoc-members:

Optimized VLM Manager
~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: yolov8.vlm.optimized_manager.OptimizedVLMManager
   :members:
   :special-members: __init__
   :undoc-members:

VLM Backends
~~~~~~~~~~~~

.. autoclass:: yolov8.vlm.claude_backend.ClaudeBackend
   :members:
   :special-members: __init__

.. autoclass:: yolov8.vlm.gemini_backend.GeminiBackend
   :members:
   :special-members: __init__

Utils Module
------------

.. automodule:: yolov8.utils
   :members:
   :undoc-members:

Configuration Schema
~~~~~~~~~~~~~~~~~~~~

.. autoclass:: yolov8.utils.system.config_schema.YOLOConfig
   :members:
   :special-members: __init__

Performance Utils
~~~~~~~~~~~~~~~~~

.. automodule:: yolov8.utils.common.performance_utils
   :members:
   :undoc-members:

Performance Monitor
~~~~~~~~~~~~~~~~~~~

.. autoclass:: yolov8.utils.performance_monitor.PerformanceMonitor
   :members:
   :special-members: __init__
