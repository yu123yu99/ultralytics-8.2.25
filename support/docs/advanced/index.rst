Advanced Topics
===============

.. toctree::
   :maxdepth: 2

   ../VLM_COMPLETE_GUIDE
   ../PERFORMANCE_OPTIMIZATION_GUIDE
   ../CICD_SETUP_GUIDE

VLM Integration
---------------

Supported Backends
~~~~~~~~~~~~~~~~~~

* **MiniCPM-V**: Local model, no API required
* **Claude**: Anthropic API, highest quality
* **Gemini**: Google API, free tier available
* **OpenAI**: GPT-4 Vision API

Backend Selection
~~~~~~~~~~~~~~~~~

Automatic selection:

.. code-block:: python

   vlm = VLMManager(backend='auto')

Manual selection:

.. code-block:: python

   # Local model
   vlm = VLMManager(backend='minicpm', model_path='models/minicpm-v-2')
   
   # API backend
   vlm = VLMManager(backend='claude')  # Requires ANTHROPIC_API_KEY

Performance Optimization
------------------------

Model Quantization
~~~~~~~~~~~~~~~~~~

Reduce memory usage by 20-50%:

.. code-block:: python

   from yolov8.vlm.optimizations import ModelQuantizer

   # 4-bit quantization
   model = ModelQuantizer.load_4bit_model('models/minicpm-v-2')
   
   # 8-bit quantization
   model = ModelQuantizer.load_8bit_model('models/minicpm-v-2')

Result Caching
~~~~~~~~~~~~~~

Avoid redundant computations:

.. code-block:: python

   from yolov8.vlm.optimizations import ResultCache

   cache = ResultCache(cache_dir='.cache/vlm', max_size=1000)
   
   # Check cache
   result = cache.get(image_path, prompt)
   if result is None:
       result = vlm.analyze(image_path, prompt)
       cache.set(image_path, prompt, result)

Batch Processing
~~~~~~~~~~~~~~~~

Improve throughput:

.. code-block:: python

   from yolov8.vlm.optimizations import BatchOptimizer

   optimizer = BatchOptimizer(batch_size=4, num_workers=2)
   results = optimizer.process_batch(items, process_func)

CI/CD Integration
-----------------

GitHub Actions
~~~~~~~~~~~~~~

The project includes pre-configured workflows:

* **CI Workflow**: Tests, linting, security scans
* **Release Workflow**: Automated releases to PyPI

See :doc:`../CICD_SETUP_GUIDE` for setup instructions.

Codecov Integration
~~~~~~~~~~~~~~~~~~~

Test coverage reporting is configured with ``codecov.yml``.

Target coverage: 70%+
