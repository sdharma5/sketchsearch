"""Sketch-Based Near-Neighbor Indexing of Cellular Neighborhoods in Spatial Omics Data.

Authors: Sai, Yash and Shaker

Modules:
    tissues     simulated tissues and neighborhood profiles (SimSpace)
    shared      functions every step uses: loading data, the split, exact search, timing, grading, saving
    exact       split.json, exact search (the answer key) and the combined results table
    minhash     weighted and binary MinHash signatures and signature scans
    lsh         the LSH index
    comparison  LSH compared with k-means, k-d tree, HNSW and FAISS
    hexagon     hexagonal ring profiles, which also record where the cell types lie around a cell
    cli         the sketchsearch command for searching your own data

Settings, costs and many cell types (Table 1, Sections 4.1 and 4.2):
    banding           the LSH setting (K, b, r) for each dataset size, picked on validation
    settings          the chosen setting for each size, saved in chosen_settings.json
    costs             every method on every dataset with one cost rule (Table 1)
    test_report       the test results by size, next to the validation results
    region_by_group   region agreement of each method, by region and by cell type
    gen_types         simulated tissues with 50 and 200 cell types (SimSpace)
    types_suite       every method on the data with 10, 50 and 200 cell types (Section 4.2)
    types_lean_check  checks that the low-memory loading gives exactly the same answers
    shared_any        the parts of shared that change for any number of cell types
    minhash_any       the parts of minhash that change for any number of cell types
    sparse_exact      exact search on a sparse table, for many cell types
    lean_load         reads a large dataset a block of rows at a time
    save_output       copies what a module prints into a text file

To run the whole project:  python run_all.py --folder <project folder>
To search your own cells:  sketchsearch cells.csv -o neighbors.csv
"""
