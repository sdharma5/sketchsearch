Sketch-Based Near-Neighbor Indexing of Cellular Neighborhoods in Spatial Omics Data
===================================================================================

``sketchsearch`` is a Python package and command-line tool for finding cells with similar *cellular neighborhoods* in spatial omics data. Each cell is described by a *neighborhood profile*, the cell-type composition of its nearest spatial neighbors. Given a query cell, ``sketchsearch`` returns the cells whose profiles are most similar under weighted Jaccard similarity, a task we call a *neighborhood query*. Search can be done exactly, with sketch-based indexes (weighted MinHash and locality-sensitive hashing), or with standard nearest-neighbor indexes (k-d tree, k-means, HNSW, FAISS).

.. figure:: _static/overview.png
   :alt: Overview of sketchsearch
   :target: _static/overview.png
   :width: 100%

   **Figure 1.** Overview of a neighborhood search. **a.** A query cell (star) and its 25 nearest neighbors (circle) in one tissue. **b.** The neighborhood profile of the query cell: the fraction of its neighbors that belong to each cell type. **c.** The weighted MinHash signature of the profile (K = 64), divided into 8 bands of 8 values for locality-sensitive hashing. Each box is colored by the cell type selected at that signature position. **d.** The cells with the most similar neighborhoods in a different tissue.

Applications of sketchsearch
----------------------------

* **Querying a neighborhood of interest.** Find every location, in one tissue sample or across many, whose cellular composition resembles a chosen neighborhood.
* **Benchmarking neighborhood search methods.** Compare exact search, weighted MinHash scans, LSH and standard indexes on the same queries, with the same grading and cost reporting.
* **Reproducing our experiments.** Rerun the full study on simulated tissues with planted regions, controlled label noise and index sizes from 1,000 to 100,000 neighborhoods.

Project
-------

``sketchsearch`` was developed for a computational genomics course project. The project asks whether sketching can make neighborhood query faster than exact search without losing accuracy. With 10 cell types and 100,000 neighborhoods, LSH is 7 to 47 times faster than exact search, but it needs much more memory, has to be re-tuned for some dataset sizes and loses the most accuracy with more cell types, while the weighted MinHash scan is slower than exact search because each signature is larger than the profile it summarizes. Because every profile sums to 1, weighted Jaccard similarity is a decreasing function of L1 distance, so standard nearest-neighbor indexes such as the k-d tree and FAISS find the exact top 10 in 0.24 and 0.07 ms, against 15.0 ms for exact search. On the published CODEX spleen and colorectal cancer datasets, with 27 and 28 cell types and 160,000 to 240,000 neighborhoods, exact search takes 20 to 30 ms per query and the k-d tree returns nearly the same matches at least ten times faster. Hexagonal ring profiles, which also record where the cell types lie around a cell, distinguish neighborhoods with the same composition but different arrangements (:doc:`hexagon`). See :doc:`method` for the details and the tutorials for the results.

Getting started with sketchsearch
---------------------------------

* See :doc:`installation` to install the package.
* Work through the :doc:`Quick start <notebooks/tutorials/quickstart>` to run a first search on simulated data.
* Follow the CODEX tutorials on the :doc:`mouse spleen <notebooks/tutorials/mouse_spleen>` and :doc:`colorectal cancer <notebooks/tutorials/colorectal_cancer>` to apply ``sketchsearch`` to published spatial proteomics data.
* See :doc:`hexagon` and the :doc:`tutorial <notebooks/tutorials/hexagon>` for hexagonal ring profiles, which also record where the cell types lie around a cell.
* Report questions and issues on `GitHub <https://github.com/sdharma5/sketchsearch>`_.

.. toctree::
   :maxdepth: 2
   :caption: General
   :hidden:

   installation
   method
   hexagon
   references

.. toctree::
   :maxdepth: 1
   :caption: Tutorials
   :hidden:

   notebooks/tutorials/quickstart
   notebooks/tutorials/mouse_spleen
   notebooks/tutorials/colorectal_cancer
   notebooks/tutorials/hexagon
