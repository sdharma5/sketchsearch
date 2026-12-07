Installation
============

``sketchsearch`` requires Python 3.9 or newer. The required dependencies (``numpy``, ``scipy`` and ``scikit-learn``) are installed automatically.

pip
---

The package can be installed directly from GitHub:

.. code-block:: bash

   pip install git+https://github.com/sdharma5/sketchsearch.git

This installs the Python package and the ``sketchsearch`` command. To check the installation:

.. code-block:: bash

   sketchsearch --help

Conda
-----

To install ``sketchsearch`` in a separate environment:

.. code-block:: bash

   conda create -n sketchsearch python=3.12
   conda activate sketchsearch
   pip install git+https://github.com/sdharma5/sketchsearch.git

Development version
-------------------

To modify the code or reproduce the full set of project experiments with ``run_all.py``, clone the repository and install it in editable mode:

.. code-block:: bash

   git clone https://github.com/sdharma5/sketchsearch.git
   cd sketchsearch
   pip install -e .
   pip install -r requirements.txt

Optional dependencies
---------------------

.. list-table::
   :header-rows: 1

   * - package
     - used for
   * - ``pandas``, ``matplotlib``
     - the tables and figures in the tutorials
   * - ``anndata``
     - reading the AnnData file in the human tonsil tutorial
   * - ``faiss-cpu``
     - ``--method faiss``
   * - ``hnswlib``
     - ``--method hnsw``
   * - ``simspace``
     - simulating new tissues (the ``tissues`` step of ``run_all.py``)

The optional search and simulation packages can be installed together:

.. code-block:: bash

   pip install "sketchsearch[fast,tissues] @ git+https://github.com/sdharma5/sketchsearch.git"
