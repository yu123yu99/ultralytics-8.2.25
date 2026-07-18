Quick Start Guide
=================

This guide will help you get started with Ultralytics YOLOv8.

Installation
------------

Prerequisites
~~~~~~~~~~~~~

* Python 3.8+
* PyTorch 2.0+
* CUDA 11.8+ (for GPU support)

Install Dependencies
~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   cd ultralytics-8.2.25
   pip install -r yolov8/requirements.txt

Optional: VLM Support
~~~~~~~~~~~~~~~~~~~~~

For VLM (Vision-Language Model) features:

.. code-block:: bash

   # For local models
   pip install transformers accelerate peft timm

   # For API backends
   pip install anthropic google-generativeai openai

Basic Usage
-----------

Command Line
~~~~~~~~~~~~

.. code-block:: bash

   # Training
   python main.py train --data-config config/coco.yaml

   # Inference
   python main.py predict --source data/images

   # Video detection
   python main.py video --source video.mp4

Python API
~~~~~~~~~~

.. code-block:: python

   from yolov8.commands import TrainCommand
   from yolov8.utils.system.config_schema import YOLOConfig

   # Load configuration
   config = YOLOConfig()

   # Create and run command
   cmd = TrainCommand(config=config)
   result = cmd.run(data_config='config/coco.yaml')

VLM Integration
~~~~~~~~~~~~~~~

.. code-block:: python

   from yolov8.vlm.vlm_manager import VLMManager

   # Use local model
   vlm = VLMManager(
       backend='minicpm',
       model_path='models/minicpm-v-2'
   )

   # Or use API
   vlm = VLMManager(backend='claude')  # Requires ANTHROPIC_API_KEY

   # Analyze image
   result = vlm.analyze('image.jpg', 'Describe this image')

Performance Optimization
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from yolov8.vlm.optimized_manager import OptimizedVLMManager

   # Use optimized manager with caching
   vlm = OptimizedVLMManager(
       backend='minicpm',
       model_path='models/minicpm-v-2',
       use_cache=True,
       use_quantization=True,
       quantization_bits=4
   )

Next Steps
----------

* Read the :doc:`api/index` for detailed API reference
* Check out :doc:`examples/index` for more examples
* Learn about :doc:`advanced/index` features
