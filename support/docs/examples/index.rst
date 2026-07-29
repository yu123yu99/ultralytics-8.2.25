Examples
========

This section contains practical examples for common use cases.

.. toctree::
   :maxdepth: 2

   ../EXAMPLES
   ../REFACTORING_EXAMPLES

Training Examples
-----------------

Basic Training
~~~~~~~~~~~~~~

.. code-block:: python

   from yolov8.commands import TrainCommand
   from yolov8.utils.system.config_schema import YOLOConfig

   config = YOLOConfig()
   cmd = TrainCommand(config=config)
   
   result = cmd.run(
       data_config='config/coco.yaml',
       epochs=100,
       batch=16
   )

Custom Configuration
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   config = YOLOConfig()
   config.set('training.epochs', 200)
   config.set('training.batch', 32)
   config.set('model.device', 'cuda:0')

Inference Examples
------------------

Single Image
~~~~~~~~~~~~

.. code-block:: python

   from yolov8.commands import PredictCommand

   cmd = PredictCommand(config=config)
   result = cmd.run(source='image.jpg')

Batch Processing
~~~~~~~~~~~~~~~~

.. code-block:: python

   images = ['img1.jpg', 'img2.jpg', 'img3.jpg']
   for img in images:
       result = cmd.run(source=img)

VLM Usage Examples
------------------

Basic Analysis
~~~~~~~~~~~~~~

.. code-block:: python

   from yolov8.vlm.vlm_manager import VLMManager

   vlm = VLMManager(backend='auto')
   result = vlm.analyze('image.jpg', 'Describe this image')

With Caching
~~~~~~~~~~~~

.. code-block:: python

   from yolov8.vlm.optimized_manager import OptimizedVLMManager

   vlm = OptimizedVLMManager(
       backend='minicpm',
       model_path='models/minicpm-v-2',
       use_cache=True
   )
   
   # First call - computes result
   result1 = vlm.analyze('image.jpg', 'Describe')
   
   # Second call - uses cache
   result2 = vlm.analyze('image.jpg', 'Describe')

Batch Analysis
~~~~~~~~~~~~~~

.. code-block:: python

   images = ['img1.jpg', 'img2.jpg', 'img3.jpg']
   prompts = ['Describe'] * 3
   
   results = vlm.analyze_batch(images, prompts)

Performance Examples
--------------------

Model Quantization
~~~~~~~~~~~~~~~~~~

.. code-block:: python

   vlm = OptimizedVLMManager(
       backend='minicpm',
       model_path='models/minicpm-v-2',
       use_quantization=True,
       quantization_bits=4  # 4-bit quantization
   )

Parallel Processing
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from yolov8.utils.common.performance_utils import ParallelProcessor

   processor = ParallelProcessor(num_workers=4)
   results = processor.process_batch(items, process_func)

Memory Management
~~~~~~~~~~~~~~~~~

.. code-block:: python

   from yolov8.utils.common.performance_utils import MemoryManager

   memory_manager = MemoryManager()
   memory_manager.log_memory_usage()
   memory_manager.optimize_memory()
