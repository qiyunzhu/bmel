Installation
============

Requirements
------------

- **Python** :math:`\ge 3.11`
- **NumPy** :math:`\ge 2.0`
- **Cython** :math:`\ge 3.1` and a C compiler with OpenMP support (e.g., GCC or
  Clang) to build the compiled Cython extensions.

``bmel`` has **no runtime dependencies other than NumPy**. ``scikit-bio`` is
strictly optional and only needed if you want to pass or convert
``skbio.DistanceMatrix`` / ``skbio.TreeNode`` objects.

OpenMP is detected by probing the configured C compiler at build time. If the
probe fails (for example Apple Clang without ``libomp``), installation still
succeeds but all kernels run single-threaded. Check the detected thread count
with::

   python -c "from bmel._c_bme_dfree import get_num_threads; print(get_num_threads())"

On macOS, build with a GCC that provides OpenMP, e.g.::

   CC=$(brew --prefix gcc)/bin/gcc-16 pip install --no-build-isolation -e .

Installing from Source
----------------------

Clone the repository and install with ``pip``:

.. code-block:: bash

   git clone git@github.com:qiyunzhu/bmel.git
   cd bmel
   pip install --no-build-isolation -e .

To enable native CPU auto-vectorization (AVX2 / AVX-512) for maximum
throughput on the local machine, set ``BMEL_NATIVE=1`` during compilation:

.. code-block:: bash

   BMEL_NATIVE=1 pip install --no-build-isolation -e .

Optional Extras
---------------

.. code-block:: bash

   pip install -e ".[skbio]"   # Optional scikit-bio interoperability
   pip install -e ".[docs]"    # Sphinx + Read the Docs theme + numpydoc
   pip install -e ".[dev]"     # pytest + ruff + scipy + scikit-bio (test dependencies)

Verifying the Installation
--------------------------

Check that the CLI entry point and Python module load cleanly:

.. code-block:: bash

   bmel --version
   bmel --help
   pytest -q tests/

Building Local Documentation
----------------------------

.. code-block:: bash

   cd docs
   make html

Then open ``docs/_build/html/index.html`` in any web browser. The HTML build
is fully self-contained and includes a ``.nojekyll`` marker for static hosting
on GitHub Pages.
