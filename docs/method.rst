Method overview
===============

This page describes how ``sketchsearch`` represents neighborhoods, how similarity is measured, and how each search method works.

Neighborhood profiles
---------------------

For each cell :math:`i`, ``sketchsearch`` finds its :math:`k` nearest neighbors within the same tissue sample (default :math:`k = 25`). The cell itself is not counted. The neighborhood profile :math:`p_i` has one entry per cell type:

.. math::

   p_i[t] = \frac{\text{number of the } k \text{ neighbors of cell } i \text{ that are of type } t}{k}.

Every profile sums to 1. Cells in samples with :math:`k` or fewer cells have no complete neighborhood and are left out.

Weighted Jaccard similarity
---------------------------

Two neighborhoods are compared with weighted Jaccard similarity:

.. math::

   J(p, q) = \frac{\sum_t \min(p_t, q_t)}{\sum_t \max(p_t, q_t)}.

:math:`J` is 1 when two neighborhoods have the same composition and 0 when they share no cell types. For each query, the goal is the 10 neighborhoods in the index with the highest :math:`J`.

Search methods
--------------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - method
     - description
   * - ``exact``
     - Computes :math:`J` between the query and every neighborhood in the index, in blocks. This is the reference answer for every other method.
   * - ``wmh_scan``
     - Computes a weighted MinHash signature of length :math:`K` for every profile, using improved consistent weighted sampling (Ioffe, 2010). Two signatures agree at a position with probability :math:`J(p, q)`, so the fraction of matching positions estimates :math:`J`. The scan ranks every neighborhood by this estimate.
   * - ``binary_minhash``
     - Standard MinHash on the set of cell types present in each neighborhood. It estimates the ordinary (unweighted) Jaccard similarity of these sets and ignores the proportions.
   * - ``lsh``
     - Splits each weighted MinHash signature into :math:`b` bands of :math:`r` values (:math:`b \times r = K`) and stores every neighborhood in one bucket per band. A query is scored exactly against only the neighborhoods that share at least one bucket with it.
   * - ``kdtree``, ``faiss``, ``hnsw``
     - Retrieves the 50 closest profiles with a k-d tree, a FAISS inverted file index or an HNSW graph, then scores these candidates exactly.
   * - ``kmeans``
     - Groups all profiles into 9 clusters, following the cellular neighborhood analysis of Schürch et al. (2020), and scores every neighborhood in the query's cluster.

All methods that return candidates finish by scoring them with the exact :math:`J`, so their reported scores are exact. The weighted MinHash scans report estimated scores.

Choosing the LSH banding
------------------------

For a pair of neighborhoods with similarity :math:`s`, the probability that the pair shares at least one band, and is therefore scored, is

.. math::

   P(\text{candidate}) = 1 - \left(1 - s^{r}\right)^{b}.

More bands with fewer rows make this curve rise earlier. More true matches are found, but more candidates are scored per query. In the project, :math:`K`, :math:`b` and :math:`r` were chosen on validation queries only, using a rule written down before the results were seen.

Relationship to L1 distance
---------------------------

Because :math:`\sum_t p_t = \sum_t q_t = 1`, the numerator and denominator of :math:`J` can be written with the L1 distance :math:`d = \lVert p - q \rVert_1`:

.. math::

   \sum_t \min(p_t, q_t) = \frac{2 - d}{2}, \qquad \sum_t \max(p_t, q_t) = \frac{2 + d}{2}, \qquad J(p, q) = \frac{2 - d}{2 + d}.

:math:`J` is a decreasing function of :math:`d`, so ranking by weighted Jaccard and ranking by L1 distance give the same order. Any exact L1 nearest-neighbor index therefore returns the exact weighted Jaccard top 10. The k-d tree and FAISS indexes in ``sketchsearch`` retrieve the 50 closest profiles by Euclidean distance, which orders profiles almost the same way, and then score them exactly, so they return almost exactly the same top 10. This explains why standard indexes perform well on fixed-size neighborhood profiles.

Evaluation
----------

Each dataset is split by tissue sample into an index, a validation set and a test set, so a query never comes from a sample in the index. Results are graded against exact search:

* **Recall (by score).** A returned neighborhood counts as correct if its exact score is at least the 10th best exact score for that query. Profiles are counts out of 25, so many neighborhoods tie, and this measure does not penalize ties that are broken differently.
* **Region agreement.** In simulated data, the fraction of returned neighborhoods that lie in the same kind of planted region as the query.
* **Cost.** Median query time, build time and index size.
