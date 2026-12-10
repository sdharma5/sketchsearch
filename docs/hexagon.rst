Hexagonal ring profiles
=======================

A neighborhood profile records the cell-type composition of a cell's 25 nearest neighbors, but not where those neighbors lie. Two neighborhoods with the same composition, for example one with tumor cells at its center and one with tumor cells along one side, have the same profile, and no search method can tell them apart. Hexagonal ring profiles add the spatial arrangement while keeping a fixed-length profile that sums to 1, so the same weighted Jaccard similarity and the same search methods apply. The code is the ``hexagon`` module, and the results below are from the project report.

.. figure:: _static/hex_layouts_tray.png
   :alt: Three layouts with the same composition, and the hexagonal grid
   :width: 100%

   **Figure 1.** **a.** Three neighborhoods with the same composition but different layouts (core, halves, mixed). **b.** The hexagonal grid around a cell: ring 0 (dark gray), the six bins of ring 1 (white, numbered 1 to 6) and ring 2 (light gray). :math:`h` is the bin size.

Method
------

**Hexagonal grid.** Each cell is surrounded by 19 regular hexagonal bins: one bin centered on the cell (ring 0), the 6 bins around it (ring 1) and the 12 bins around those (ring 2). Every nearby cell of the same tissue sample falls in exactly one bin. The cell itself is not counted.

**Bin size.** The bin size :math:`h`, the distance from the center of a bin to its corners, is set separately for every cell to :math:`d_6`, the distance to its 6th nearest neighbor. Bins are therefore larger in sparse tissue and smaller in dense tissue. Each bin holds about 5 cells and the grid about 92. With three rings, the grid contained all 25 nearest neighbors in every test neighborhood.

**Profile types.** With :math:`T` cell types, five profile types are compared. The names are those used in the report.

.. list-table::
   :header-rows: 1
   :widths: 22 12 10 56

   * - profile type
     - code name
     - length
     - counts
   * - Counting
     - ``C``
     - :math:`T`
     - each cell type among the 25 nearest neighbors (the standard neighborhood profile)
   * - Shells
     - ``S``
     - :math:`2T`
     - each cell type among the 8 nearest neighbors, and among the next 17
   * - Counting-big
     - ``C-big h=d6``
     - :math:`T`
     - each cell type over all bins of the grid, without separating the rings
   * - Rings
     - ``R h=d6 equal``
     - :math:`3T`
     - each cell type in ring 0, ring 1 and ring 2
   * - Rings with direction
     - ``D h=d6 equal``
     - :math:`8T`
     - each cell type in ring 0, in each of the 6 bins of ring 1, and in ring 2

**Ring weighting.** In Rings and Rings with direction, each ring is weighted equally. If :math:`c_{k,t}` is the number of cells of type :math:`t` in ring :math:`k`, :math:`N_k` the number of cells in ring :math:`k` and :math:`m` the number of rings that are not empty, the profile entry is :math:`c_{k,t} / (N_k \, m)`, so each ring makes up :math:`1/m` of the profile and the profile sums to 1. In Rings with direction, the six bins of ring 1 share ring 1's part. The alternative, weighting every cell equally (:math:`c_{k,t}` divided by the total number of cells in the grid), was also tested.

**Rotations.** The six bins of ring 1 lie at the same distance from the cell, and keeping them apart records on which side the cell types lie. Rotating a neighborhood by 60 degrees moves each ring-1 bin to the next one, so two Rings-with-direction profiles are compared under all six rotations of ring 1:

.. math::

   J_{\text{rot}}(p, q) = \max_{r = 0, \dots, 5} J(p, \rho^r q),

where :math:`\rho^r q` is :math:`q` with its ring-1 bins shifted by :math:`r` positions. The other profile types use :math:`J` directly.

**Fast search.** Exact search with :math:`J_{\text{rot}}` is slower than with Counting (16.1 against 1.2 ms per query at 10,000 neighborhoods), because the profiles are longer and each is compared six times. The fast search uses a FAISS inverted file index with :math:`\sqrt{n}` clusters, as in the method comparison. For each of the query's six rotations, it retrieves the 100 closest profiles from the 16 closest clusters, then scores the pooled candidates exactly with :math:`J_{\text{rot}}`.

Evaluation
----------

**Arrangement test.** Synthetic test neighborhoods with a known layout are built so that composition alone cannot distinguish them. Each has 5, 8 or 12 cells of type A among the 25 nearest neighbors of its center cell, placed as a core (the nearest cells), as halves (the cells furthest to one side of a line through the center) or mixed (at random). Every other cell has one of the 9 other cell types. For each of three seeds there are 1,800 neighborhoods, split into an index of 1,080 (360 of each layout), 360 validation queries and 360 test queries. **Layout agreement** is the fraction of a query's 10 best matches that have the same layout as the query. Random matches give 0.333.

**Region agreement.** On the simulated tissues (10,000 neighborhoods, validation queries), the fraction of the 10 best matches that lie in the same kind of planted region as the query, as in the main study.

Results
-------

Layout agreement on the test queries, mean of three seeds, and region agreement on the simulated tissues, with 10 cell types:

=====================  =========  ======  =====  ================  ================
profile type           overall    halves  mixed  10% wrong labels  region agreement
=====================  =========  ======  =====  ================  ================
Counting               0.331      0.324   0.334  0.335             0.877
Counting-big           0.333      0.333   0.334  0.332             0.795
Shells                 0.704      0.601   0.515  **0.673**         0.883
Rings                  0.681      0.570   0.489  0.614             0.881
Rings with direction   **0.739**  0.653   0.581  0.656             0.879
=====================  =========  ======  =====  ================  ================

.. figure:: _static/arrangement_test_types10.png
   :alt: Layout agreement by layout of the query
   :width: 80%

   **Figure 2.** Layout agreement of the 10 best matches by layout of the query (test queries, 10 cell types). Bars show the mean of three seeds and error bars the lowest and highest seed. The dashed line marks random matches.

* Rings with direction has the highest layout agreement overall, and the highest on the halves and mixed layouts, which differ only in on which side of the center the type-A cells lie.
* Counting-big covers the same cells as the grid but has no rings, and its layout agreement stays at chance. The improvement therefore comes from the arrangement, not from counting more cells.
* With 10% of the cell labels replaced at random, Shells is slightly ahead of Rings with direction. Each bin holds only about 5 cells, so a wrong label changes a larger share of its counts.
* Region agreement on the simulated tissues is the same as for Counting (0.879 against 0.877).
* A Rings-with-direction profile stores 80 numbers (640 bytes) against 10 for Counting. At 100,000 neighborhoods, the fast search returns 99.0% of the exact top 10 and is on average 119 times faster than exact search.

Reproducing the results
-----------------------

The ``hexagon`` step of ``run_all.py`` runs every part. The arrangement test needs no data. Region agreement, cost and the fast search use the simulated tissues from the ``tissues`` and ``splits`` steps, and are skipped if those are missing:

.. code-block:: bash

   python run_all.py --folder /path/to/project --steps hexagon

Single parts can be run from Python:

.. code-block:: python

   import os
   os.environ['SKETCHSEARCH_FOLDER'] = '/path/to/project'   # read when the module is imported
   from sketchsearch import hexagon

   hexagon.arrangement_test()              # layout agreement (Figure 2)
   hexagon.arrangement_test(wrong=10)      # with 10% wrong labels
   hexagon.plot_arrangement_test()         # Figure 2

Results are saved in ``results/synthetic/hexagon/`` in the project folder. The :doc:`hexagonal ring profiles tutorial <notebooks/tutorials/hexagon>` walks through the arrangement test. ``reproduce/README.md`` in the repository lists every part with the values it should print, and the saved results behind the report.
