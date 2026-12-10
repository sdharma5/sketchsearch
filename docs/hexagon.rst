Hexagon tray: seeing how cells are arranged
===========================================

A neighborhood profile counts the cell types among the 25 nearest cells. It says *how many* cells of each type are near a cell, but not *where* they are. Neighborhoods with the same counts but different arrangements, for example tumor cells in the middle, on one side, or spread out, get the same profile, and the search cannot tell them apart. The hexagon tray adds the arrangement while keeping a fixed-length profile and the same weighted Jaccard score.

.. figure:: _static/hex_layouts_tray.png
   :alt: Three layouts with the same counts, and the hexagon tray
   :width: 100%

   **a.** Three neighborhoods with the same counts but different layouts (core, halves, mixed). **b.** The tray: 19 hexagon cups in ring 0 (dark), ring 1 (white, cups 1 to 6) and ring 2 (light), centered on the center cell; *h* is the cup size.

Method
------

**The tray.** For each center cell, 19 regular hexagon cups are laid on the tissue, the middle cup centered on the cell. Ring 0 is the middle cup, ring 1 the 6 cups around it, ring 2 the 12 cups around those. Every nearby cell falls in exactly one cup.

**Cup size.** The cup size *h* (middle of a cup to a corner) is the center cell's distance to its 6th nearest cell, d6. It is measured again for every cell, so cups are bigger in sparse tissue and smaller in dense tissue, and each cup holds about 5 cells (about 92 in the tray). Three rings are needed so that the tray always holds the 25 nearest cells.

**Descriptions.** With *T* cell types:

======================  =======  ==========================================================
Description             Numbers  What it counts
======================  =======  ==========================================================
Counting                T        each type among the 25 nearest cells
Shells                  2T       each type among the nearest 8 cells, and among the next 17
Counting-big            T        each type over all cells in the tray, no rings
Rings                   3T       each type in ring 0, ring 1 and ring 2
Rings with direction    8T       ring 0, each of the 6 cups of ring 1, and ring 2
======================  =======  ==========================================================

In Rings and Rings with direction each ring makes up one third of the profile. Ring 1's six cups all lie at the same distance from the center cell, so keeping them apart shows which side the cells are on. Two Rings-with-direction profiles are compared at the 6 turns of the tray (moving the ring-1 cups round by 0 to 5 places), and the best weighted Jaccard score is kept.

**Fast search.** Comparing 6 turns against every profile is slow for large libraries. FAISS (IVF, square root of *n* groups) first returns, for each of the query's 6 turns, the 100 nearest profiles from the 16 nearest groups; only this pooled shortlist gets the exact 6-turn score.

Results
-------

**Arrangement test.** Test neighborhoods with a known layout (core, halves or mixed) of 5, 8 or 12 A cells among the 25 nearest cells, built so that the counts tell nothing about the layout; every other cell has one of the nine other cell types. The library holds 1,080 neighborhoods, 360 of each layout. The same-layout share is the share of each query's 10 best matches with the query's layout (guessing gives 0.333). Region matching is the share of a query's 10 best matches from the query's tissue region, on the simulated tissue. 10 cell types, mean of three seeds, 360 final-test queries each:

====================  =========  ======  =====  ================  ======
Description           Overall    Halves  Mixed  10% wrong labels  Region
====================  =========  ======  =====  ================  ======
Counting              0.331      0.324   0.334  0.335             0.877
Counting-big          0.333      0.333   0.334  0.332             0.795
Shells                0.704      0.601   0.515  **0.673**         0.883
Rings                 0.681      0.570   0.489  0.614             0.881
Rings with direction  **0.739**  0.653   0.581  0.656             0.879
====================  =========  ======  =====  ================  ======

.. figure:: _static/arrangement_test_types10.png
   :alt: Arrangement test by layout
   :width: 80%

   Same-layout share of the 10 best matches by layout of the query, with 10 cell types. Error bars: lowest to highest seed.

- Rings with direction finds the right layout most often, and it is the best on the halves and mixed layouts, which differ only in which side the A cells are on.
- Counting-big, which sees the same cells as the tray but no arrangement, stays at a guess: the gain comes from the arrangement, not from seeing more cells.
- With 10% wrong cell labels, Shells is slightly ahead: each cup holds only about 5 cells, so wrong labels weigh more.
- Region matching stays at the level of Counting.
- Rings with direction stores 80 numbers (640 bytes) per profile, against 10 for Counting. The fast search found 99.0% of the exact top 10 at 100,000 neighborhoods and was on average 119 times faster than exact search.

Running it
----------

The code is the ``hexagon`` module of the package, ``sketchsearch/hexagon.py``, and runs as the ``hexagon`` step of ``run_all.py``. The arrangement test needs no data; region matching, cost and the fast search use the simulated tissues from the ``tissues`` and ``splits`` steps, and parts whose data is missing are skipped:

.. code-block:: bash

   python run_all.py --folder /path/to/project --steps hexagon

One part at a time, from Python:

.. code-block:: python

   import os
   os.environ['SKETCHSEARCH_FOLDER'] = '/path/to/project'   # read when the module is imported
   from sketchsearch import hexagon

   hexagon.arrangement_test()              # main result
   hexagon.arrangement_test(wrong=10)      # 10% wrong labels
   hexagon.plot_arrangement_test()         # the figure above

Results go to ``results/synthetic/hexagon/`` in the project folder. The :doc:`hexagon tray tutorial <notebooks/tutorials/hexagon>` walks through the arrangement test, and ``reproduce/README.md`` lists every part, the numbers it should print and the saved results behind the report.
