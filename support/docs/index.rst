Ultralytics YOLOv8 Documentation
=================================

Welcome to the Ultralytics YOLOv8 documentation!

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   quickstart
   api/index
   examples/index
   advanced/index

.. toctree::
   :maxdepth: 1
   :caption: Guides:

   QUICK_START
   CONFIG_GUIDE
   BEST_PRACTICES
   LLAVA_GUIDE
   CI_CD_TESTING
   SPHINX_GUIDE

Quick Start
-----------

Installation
~~~~~~~~~~~~

.. code-block:: bash

   pip install -r yolov8/requirements.txt

Basic Usage
~~~~~~~~~~~

.. code-block:: python

   from yolov8.vlm.vlm_manager import VLMManager

   # Create VLM manager
   vlm = VLMManager(backend='auto')

   # Analyze image
   result = vlm.analyze('image.jpg', 'Describe this image')
   print(result)

Features
--------

* **Modular Architecture**: Clean command-based structure
* **VLM Integration**: Support for multiple vision-language models
* **Performance Optimized**: Quantization, caching, and batch processing
* **Well Tested**: 65%+ test coverage
* **CI/CD Ready**: GitHub Actions workflows included

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
